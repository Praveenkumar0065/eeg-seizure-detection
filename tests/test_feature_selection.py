"""Tests comparing Mutual Information, mRMR, and Random Forest channel selection."""

import numpy as np

from src.data.harmonization import CANONICAL_CHANNELS
from src.data.tusz_loader import generate_synthetic_tusz_dataset
from src.features.extractor import extract_channel_features
from src.features.selection import compare_selection_methods, rank_channels
from src.preprocessing.eeg_preprocess import preprocess_recording


def test_feature_extraction_and_selection_methods():
    recordings = generate_synthetic_tusz_dataset(num_patients=6, recordings_per_patient=2, seed=7)
    wins, lbls = [], []
    for rec in recordings:
        w, y = preprocess_recording(rec.signals, rec.seizure_intervals_sec, fs=rec.fs)
        if len(w) > 0:
            wins.append(w)
            lbls.append(y)

    X = np.concatenate(wins, axis=0)
    y = np.concatenate(lbls, axis=0)
    feats = extract_channel_features(X, fs=256.0)
    assert feats.shape == (len(X), len(CANONICAL_CHANNELS), 11)

    comparison = compare_selection_methods(feats, y, CANONICAL_CHANNELS, seed=7)
    assert set(comparison.keys()) == {"mutual_info", "mrmr", "random_forest"}
    for method, ordered in comparison.items():
        assert len(ordered) == len(CANONICAL_CHANNELS)
        assert set(ordered) == set(CANONICAL_CHANNELS)
        # Focal seizure channels (FP1, FP2, F7, F8, T3, T4) should rank near the top
        focal = {"FP1", "FP2", "F7", "F8", "T3", "T4"}
        assert len(set(ordered[:5]) & focal) >= 2, f"{method} failed to prioritize focal channels"

    idx_order = rank_channels(feats, y, method="mrmr", seed=7)
    assert len(idx_order) == len(CANONICAL_CHANNELS)
