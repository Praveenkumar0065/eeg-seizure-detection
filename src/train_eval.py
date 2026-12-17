"""End-to-end Stage 1 training and evaluation across K-channel configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.harmonization import CANONICAL_CHANNELS
from src.data.splits import create_patient_independent_splits
from src.data.tusz_loader import EEGRecording, generate_synthetic_tusz_dataset, load_tusz_edf_recording
from src.features.extractor import extract_channel_features
from src.features.selection import rank_channels
from src.models.stage1_detector import Stage1SeizureDetector
from src.preprocessing.eeg_preprocess import preprocess_recording


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_window_dataset(
    recordings: List[EEGRecording],
    config: dict,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Preprocess all recordings into (X_windows, y_labels, patient_ids)."""
    all_windows: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_patients: List[str] = []

    for rec in recordings:
        windows, labels = preprocess_recording(
            rec.signals,
            seizure_intervals_sec=rec.seizure_intervals_sec,
            fs=rec.fs,
            window_sec=config["window_sec"],
            stride_sec=config["stride_sec"],
            bandpass_low_hz=config["bandpass_low_hz"],
            bandpass_high_hz=config["bandpass_high_hz"],
            notch_freq_hz=config["notch_freq_hz"],
            max_abs_uv=config["max_abs_uv"],
            max_kurtosis=config["max_kurtosis"],
        )
        if len(windows) > 0:
            all_windows.append(windows)
            all_labels.append(labels)
            all_patients.extend([rec.patient_id] * len(windows))

    if not all_windows:
        raise RuntimeError("No valid EEG windows remained after preprocessing.")

    return np.concatenate(all_windows, axis=0), np.concatenate(all_labels, axis=0), all_patients


def compute_clinical_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute Sensitivity, Specificity, F1-score, ROC-AUC, and PR-AUC."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    has_both = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both else 0.0

    return {
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
    }


def train_and_evaluate_k(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_channels: np.ndarray,
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """Train frozen Stage 1 detector on selected K channels and evaluate on untouched test set."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = torch.tensor(X_train[:, selected_channels, :], dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)
    X_va = torch.tensor(X_val[:, selected_channels, :], dtype=torch.float32)
    X_te = torch.tensor(X_test[:, selected_channels, :], dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)

    pos_count = max(float(np.sum(y_train == 1)), 1.0)
    neg_count = max(float(np.sum(y_train == 0)), 1.0)
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32, device=device)

    model = Stage1SeizureDetector(in_channels=len(selected_channels)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_f1 = -1.0
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_va.to(device))).cpu().numpy()
        val_f1 = compute_clinical_metrics(y_val, val_probs)["f1_score"]
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_te.to(device))).cpu().numpy()

    return compute_clinical_metrics(y_test, test_probs)


def run_stage1_experiment(config: dict, recordings: List[EEGRecording]) -> Dict[str, dict]:
    """Run full patient-independent Stage 1 experiment across selection methods and K values."""
    X, y, patient_ids = build_window_dataset(recordings, config)
    splits = create_patient_independent_splits(
        patient_ids,
        y,
        test_size=config["test_size"],
        val_size=config["val_size"],
        seed=config["seed"],
    )

    X_train, y_train = X[splits.train_idx], y[splits.train_idx]
    X_val, y_val = X[splits.val_idx], y[splits.val_idx]
    X_test, y_test = X[splits.test_idx], y[splits.test_idx]

    # Feature extraction and channel selection strictly on training-fold data
    train_features = extract_channel_features(X_train, fs=config["sampling_rate_hz"])

    results: Dict[str, dict] = {}
    for method in config["selection_methods"]:
        ranked_idx = rank_channels(train_features, y_train, method=method, seed=config["seed"])
        method_results: Dict[str, dict] = {}
        for k_spec in config["k_values"]:
            k = len(CANONICAL_CHANNELS) if k_spec == "all" else int(k_spec)
            selected = ranked_idx[:k]
            metrics = train_and_evaluate_k(
                X_train, y_train, X_val, y_val, X_test, y_test,
                selected_channels=selected,
                epochs=config["epochs"],
                batch_size=config["batch_size"],
                lr=config["learning_rate"],
                seed=config["seed"],
            )
            method_results[f"K={k_spec}"] = {
                "channels": [CANONICAL_CHANNELS[i] for i in selected],
                "metrics": metrics,
            }
        results[method] = method_results
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 Patient-Independent EEG Seizure Detection")
    parser.add_argument("--config", default="configs/stage1_config.json", help="Path to Stage 1 JSON config")
    parser.add_argument("--tusz-dir", default=None, help="Optional path to TUSZ EDF directory")
    parser.add_argument("--output", default="outputs/stage1_results.json", help="Where to save metrics JSON")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.tusz_dir:
        edf_files = sorted(Path(args.tusz_dir).rglob("*.edf"))
        if not edf_files:
            raise FileNotFoundError(f"No .edf files found in {args.tusz_dir}")
        recordings = [
            load_tusz_edf_recording(p, patient_id=p.parent.name, target_fs=config["sampling_rate_hz"])
            for p in edf_files
        ]
    else:
        recordings = generate_synthetic_tusz_dataset(seed=config["seed"])

    results = run_stage1_experiment(config, recordings)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
