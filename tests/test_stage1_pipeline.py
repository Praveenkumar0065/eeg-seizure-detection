"""End-to-end integration tests for the frozen Stage 1 PyTorch pipeline."""

import torch

from src.data.tusz_loader import generate_synthetic_tusz_dataset
from src.models.stage1_detector import Stage1SeizureDetector
from src.models.stage2_multiview_stub import MultiViewSeizureLocalizerStub
from src.train_eval import run_stage1_experiment


def test_stage1_model_forward_shapes():
    for k in (1, 3, 5, 10, 19):
        model = Stage1SeizureDetector(in_channels=k)
        x = torch.randn(4, k, 1024)
        logits = model(x)
        assert logits.shape == (4,)


def test_stage2_stub_does_not_replace_stage1():
    stub = MultiViewSeizureLocalizerStub(num_channels=19)
    try:
        stub(torch.randn(2, 19, 1024))
        assert False, "Expected NotImplementedError for Stage 2 stub"
    except NotImplementedError:
        pass


def test_end_to_end_stage1_k_ablation():
    config = {
        "sampling_rate_hz": 256,
        "window_sec": 4.0,
        "stride_sec": 2.0,
        "bandpass_low_hz": 0.5,
        "bandpass_high_hz": 45.0,
        "notch_freq_hz": 60.0,
        "max_abs_uv": 500.0,
        "max_kurtosis": 15.0,
        "k_values": [1, 3, 5, 10, "all"],
        "selection_methods": ["mutual_info", "mrmr", "random_forest"],
        "test_size": 0.2,
        "val_size": 0.15,
        "batch_size": 16,
        "epochs": 3,
        "learning_rate": 0.001,
        "seed": 42,
    }
    recordings = generate_synthetic_tusz_dataset(num_patients=10, recordings_per_patient=2, seed=42)
    results = run_stage1_experiment(config, recordings)

    for method in config["selection_methods"]:
        assert method in results
        for k_label in ("K=1", "K=3", "K=5", "K=10", "K=all"):
            entry = results[method][k_label]
            metrics = entry["metrics"]
            for key in ("sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc"):
                assert 0.0 <= metrics[key] <= 1.0
