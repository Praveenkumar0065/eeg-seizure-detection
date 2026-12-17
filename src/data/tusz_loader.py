"""TUSZ EDF loader and synthetic EEG generator for reproducible offline validation."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.data.harmonization import CANONICAL_CHANNELS, harmonize_channels


@dataclass
class EEGRecording:
    """Container for a single harmonized EEG recording."""
    patient_id: str
    recording_id: str
    signals: np.ndarray  # shape: (C, T)
    fs: float
    channel_names: List[str]
    available_mask: np.ndarray  # shape: (C,)
    seizure_intervals_sec: List[Tuple[float, float]]


def parse_tusz_annotations(annotation_path: Path) -> List[Tuple[float, float]]:
    """Parse TUSZ .csv or .tse seizure annotation intervals (start_sec, stop_sec)."""
    intervals: List[Tuple[float, float]] = []
    if not annotation_path.exists():
        return intervals

    suffix = annotation_path.suffix.lower()
    if suffix == ".csv":
        with annotation_path.open("r", encoding="utf-8") as f:
            lines = [line for line in f if not line.startswith("#") and line.strip()]
        reader = csv.DictReader(lines)
        for row in reader:
            label = (row.get("label") or "").strip().lower()
            if label and label != "bckg":
                intervals.append((float(row["start_time"]), float(row["stop_time"])))
    elif suffix == ".tse":
        with annotation_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("version") or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 3 and parts[2].lower() != "bckg":
                    intervals.append((float(parts[0]), float(parts[1])))
    return intervals


def load_tusz_edf_recording(
    edf_path: Path,
    patient_id: str,
    target_fs: float = 256.0,
) -> EEGRecording:
    """Load a TUSZ .edf recording with MNE, resample, and harmonize to 10-20 channels."""
    import mne  # Lazy import so synthetic tests don't require MNE unless EDF is loaded

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    if abs(raw.info["sfreq"] - target_fs) > 1e-3:
        raw.resample(target_fs, verbose="ERROR")

    # Convert Volts -> microvolts
    data_uv = raw.get_data() * 1e6
    harmonized, mask = harmonize_channels(data_uv, list(raw.ch_names), CANONICAL_CHANNELS)

    ann_csv = edf_path.with_suffix(".csv")
    ann_tse = edf_path.with_suffix(".tse")
    intervals = parse_tusz_annotations(ann_csv if ann_csv.exists() else ann_tse)

    return EEGRecording(
        patient_id=patient_id,
        recording_id=edf_path.stem,
        signals=harmonized,
        fs=target_fs,
        channel_names=list(CANONICAL_CHANNELS),
        available_mask=mask,
        seizure_intervals_sec=intervals,
    )


def generate_synthetic_tusz_dataset(
    num_patients: int = 12,
    recordings_per_patient: int = 2,
    duration_sec: float = 32.0,
    fs: float = 256.0,
    seed: int = 42,
) -> List[EEGRecording]:
    """
    Generate realistic multi-patient synthetic EEG recordings with heterogeneous montages
    and localized ictal spike-wave bursts for offline pipeline verification and testing.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_sec * fs)) / fs
    recordings: List[EEGRecording] = []

    # Informative focal seizure channels (temporal/frontal)
    focal_indices = [0, 1, 10, 11, 12, 13]

    for p_idx in range(num_patients):
        patient_id = f"pat_{p_idx:03d}"
        for r_idx in range(recordings_per_patient):
            # Simulate background 1/f + alpha (10 Hz) + theta (5 Hz) EEG in microvolts
            signals = rng.normal(0.0, 12.0, size=(len(CANONICAL_CHANNELS), len(t))).astype(np.float32)
            for c_idx in range(len(CANONICAL_CHANNELS)):
                phase = rng.uniform(0, 2 * np.pi)
                signals[c_idx] += (15.0 * np.sin(2 * np.pi * 10.0 * t + phase)).astype(np.float32)
                signals[c_idx] += (10.0 * np.sin(2 * np.pi * 5.5 * t + phase * 0.5)).astype(np.float32)

            # Inject a seizure interval in half the recordings
            seizure_intervals: List[Tuple[float, float]] = []
            if (p_idx + r_idx) % 2 == 0:
                s_start = 8.0
                s_end = 20.0
                seizure_intervals.append((s_start, s_end))
                mask = (t >= s_start) & (t <= s_end)
                # High-amplitude rhythmic 3 Hz + 18 Hz spike-wave burst on focal channels
                burst = (
                    65.0 * np.sin(2 * np.pi * 3.0 * t[mask])
                    + 35.0 * np.sin(2 * np.pi * 18.0 * t[mask])
                ).astype(np.float32)
                for c_idx in focal_indices:
                    signals[c_idx, mask] += burst
                # Mild propagation to neighboring channels
                for c_idx in [2, 3, 14, 15]:
                    signals[c_idx, mask] += 0.35 * burst

            # Simulate TUSZ-style raw channel labels (with aliases) and occasional missing channel
            raw_names = [f"EEG {ch}-REF" for ch in CANONICAL_CHANNELS]
            raw_names[12] = "EEG T7-LE"  # Alias for T3
            raw_names[13] = "EEG T8-LE"  # Alias for T4
            harmonized, avail_mask = harmonize_channels(signals, raw_names, CANONICAL_CHANNELS)

            recordings.append(
                EEGRecording(
                    patient_id=patient_id,
                    recording_id=f"{patient_id}_rec_{r_idx:02d}",
                    signals=harmonized,
                    fs=fs,
                    channel_names=list(CANONICAL_CHANNELS),
                    available_mask=avail_mask,
                    seizure_intervals_sec=seizure_intervals,
                )
            )

    return recordings
