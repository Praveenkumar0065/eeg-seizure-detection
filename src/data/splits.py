"""Patient-independent splitting with strict anti-leakage verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit


@dataclass
class PatientSplits:
    """Disjoint patient-level train, validation, and untouched test indices."""
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_patients: Set[str]
    val_patients: Set[str]
    test_patients: Set[str]

    def assert_no_leakage(self) -> None:
        """Raise AssertionError if any patient appears in more than one split."""
        assert self.train_patients.isdisjoint(self.val_patients), "Patient leakage between train and val!"
        assert self.train_patients.isdisjoint(self.test_patients), "Patient leakage between train and test!"
        assert self.val_patients.isdisjoint(self.test_patients), "Patient leakage between val and test!"

        all_idx = set(self.train_idx.tolist()) | set(self.val_idx.tolist()) | set(self.test_idx.tolist())
        total_len = len(self.train_idx) + len(self.val_idx) + len(self.test_idx)
        assert len(all_idx) == total_len, "Sample index overlap detected across splits!"


def create_patient_independent_splits(
    patient_ids: Sequence[str],
    labels: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.15,
    seed: int = 42,
) -> PatientSplits:
    """
    Split window indices into strictly disjoint patient groups for train, val, and test.
    """
    patient_arr = np.asarray(patient_ids)
    unique_patients = np.unique(patient_arr)
    if len(unique_patients) < 3:
        raise ValueError(f"Need at least 3 distinct patients for train/val/test split, got {len(unique_patients)}")

    # First carve out the untouched test set by patient_id
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(np.zeros(len(labels)), labels, groups=patient_arr))

    # Then split remaining patients into train and validation
    relative_val_size = val_size / max(1.0 - test_size, 1e-6)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val_size, random_state=seed + 1)
    rel_train_idx, rel_val_idx = next(
        gss_val.split(
            np.zeros(len(trainval_idx)),
            labels[trainval_idx],
            groups=patient_arr[trainval_idx],
        )
    )
    train_idx = trainval_idx[rel_train_idx]
    val_idx = trainval_idx[rel_val_idx]

    splits = PatientSplits(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        train_patients=set(patient_arr[train_idx].tolist()),
        val_patients=set(patient_arr[val_idx].tolist()),
        test_patients=set(patient_arr[test_idx].tolist()),
    )
    splits.assert_no_leakage()
    return splits
