"""Channel & feature importance comparison: Mutual Information, mRMR, and Random Forest."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif


def _compute_mi_scores(X_flat: np.ndarray, y: np.ndarray, seed: int = 42) -> np.ndarray:
    """Compute Mutual Information between each feature column and binary seizure label."""
    return mutual_info_classif(X_flat, y, discrete_features=False, random_state=seed)


def _compute_mrmr_channel_ranking(
    channel_scores_per_feature: np.ndarray,
    channel_summary: np.ndarray,
) -> np.ndarray:
    """
    Minimum Redundancy Maximum Relevance (mRMR) channel ranking.

    Relevance is the mean MI of each channel's features with the seizure label;
    Redundancy is the mean absolute correlation between candidate channel and already selected channels.
    """
    n_channels = channel_summary.shape[1]
    relevance = np.mean(channel_scores_per_feature, axis=1)
    corr_matrix = np.abs(np.corrcoef(channel_summary, rowvar=False))
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    selected: List[int] = []
    remaining = list(range(n_channels))

    # First channel: highest relevance
    first = int(np.argmax(relevance))
    selected.append(first)
    remaining.remove(first)

    while remaining:
        best_ch = remaining[0]
        best_score = -np.inf
        for ch in remaining:
            redundancy = float(np.mean([corr_matrix[ch, s] for s in selected]))
            score = float(relevance[ch]) - redundancy
            if score > best_score:
                best_score = score
                best_ch = ch
        selected.append(best_ch)
        remaining.remove(best_ch)

    # Convert ranking into normalized importance scores (highest for rank 0)
    scores = np.zeros(n_channels, dtype=np.float64)
    for rank, ch in enumerate(selected):
        scores[ch] = float(n_channels - rank) / float(n_channels)
    return scores


def rank_channels(
    features: np.ndarray,
    labels: np.ndarray,
    method: str = "mutual_info",
    seed: int = 42,
) -> np.ndarray:
    """
    Rank EEG channels strictly using training-fold features (N_train, C, F) and labels.

    Supported methods: 'mutual_info', 'mrmr', 'random_forest'.
    Returns channel indices sorted from most important to least important.
    """
    scores = compute_channel_importance_scores(features, labels, method=method, seed=seed)
    return np.argsort(-scores)


def compute_channel_importance_scores(
    features: np.ndarray,
    labels: np.ndarray,
    method: str = "mutual_info",
    seed: int = 42,
) -> np.ndarray:
    """Compute per-channel importance scores (shape: (C,)) using the specified method."""
    if features.ndim != 3:
        raise ValueError(f"Expected 3D features (N, C, F), got {features.shape}")

    n_samples, n_channels, n_feats = features.shape
    X_flat = features.reshape(n_samples, n_channels * n_feats)

    if method == "mutual_info":
        mi = _compute_mi_scores(X_flat, labels, seed=seed).reshape(n_channels, n_feats)
        return np.mean(mi, axis=1)

    if method == "mrmr":
        mi = _compute_mi_scores(X_flat, labels, seed=seed).reshape(n_channels, n_feats)
        # Summarize each channel by its RMS/mean energy (feature index 2) for redundancy calc
        channel_summary = features[:, :, 2]
        return _compute_mrmr_channel_ranking(mi, channel_summary)

    if method == "random_forest":
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        rf.fit(X_flat, labels)
        imp = rf.feature_importances_.reshape(n_channels, n_feats)
        return np.sum(imp, axis=1)

    raise ValueError(f"Unknown channel selection method: {method!r}")


def compare_selection_methods(
    features: np.ndarray,
    labels: np.ndarray,
    channel_names: List[str],
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Compare top-ranked channel orders across Mutual Information, mRMR, and Random Forest."""
    results: Dict[str, List[str]] = {}
    for method in ("mutual_info", "mrmr", "random_forest"):
        order = rank_channels(features, labels, method=method, seed=seed)
        results[method] = [channel_names[idx] for idx in order]
    return results
