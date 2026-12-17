"""Tests ensuring strict patient-independent splitting and zero data leakage."""

import numpy as np
import pytest

from src.data.splits import create_patient_independent_splits


def test_patient_independent_splits_disjoint():
    rng = np.random.default_rng(42)
    patient_ids = []
    labels = []
    for p in range(15):
        n_win = 10
        patient_ids.extend([f"pat_{p:02d}"] * n_win)
        labels.extend(rng.integers(0, 2, size=n_win).tolist())

    splits = create_patient_independent_splits(
        patient_ids, np.asarray(labels), test_size=0.2, val_size=0.15, seed=42
    )
    splits.assert_no_leakage()
    assert len(splits.train_patients) > 0
    assert len(splits.val_patients) > 0
    assert len(splits.test_patients) > 0
    assert len(splits.train_idx) + len(splits.val_idx) + len(splits.test_idx) == len(patient_ids)


def test_split_requires_at_least_three_patients():
    with pytest.raises(ValueError):
        create_patient_independent_splits(["p1", "p1", "p2", "p2"], np.array([0, 1, 0, 1]))
