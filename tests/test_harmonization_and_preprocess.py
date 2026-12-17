"""Tests for EEG channel harmonization, filtering, artifact rejection, and segmentation."""

import numpy as np

from src.data.harmonization import CANONICAL_CHANNELS, harmonize_channels, normalize_channel_name
from src.preprocessing.eeg_preprocess import (
    bandpass_filter,
    notch_filter,
    preprocess_recording,
    reject_artifact_windows,
    zscore_normalize,
)


def test_normalize_channel_name_aliases():
    assert normalize_channel_name("EEG FP1-REF") == "FP1"
    assert normalize_channel_name("EEG T7-LE") == "T3"
    assert normalize_channel_name("T8-AVG") == "T4"
    assert normalize_channel_name("P7") == "T5"
    assert normalize_channel_name("EEG P8-REF") == "T6"


def test_harmonize_channels_orders_and_pads():
    raw_names = ["EEG T7-LE", "EEG FP1-REF", "EEG CZ-REF"]
    raw = np.ones((3, 512), dtype=np.float32)
    raw[0] *= 2.0
    raw[1] *= 3.0
    raw[2] *= 4.0

    harmonized, mask = harmonize_channels(raw, raw_names, CANONICAL_CHANNELS)
    assert harmonized.shape == (len(CANONICAL_CHANNELS), 512)
    assert mask[CANONICAL_CHANNELS.index("FP1")]
    assert mask[CANONICAL_CHANNELS.index("T3")]
    assert mask[CANONICAL_CHANNELS.index("CZ")]
    assert not mask[CANONICAL_CHANNELS.index("O2")]
    assert np.allclose(harmonized[CANONICAL_CHANNELS.index("FP1")], 3.0)
    assert np.allclose(harmonized[CANONICAL_CHANNELS.index("T3")], 2.0)


def test_artifact_rejection_removes_spike_windows():
    fs = 256.0
    clean = np.random.default_rng(0).normal(0, 15, size=(4, 19, 1024)).astype(np.float32)
    # Inject extreme amplitude spike into window 2
    clean[2, 0, 100] = 2000.0
    labels = np.array([0, 1, 0, 1], dtype=np.int64)

    kept, kept_labels, mask = reject_artifact_windows(clean, labels, max_abs_uv=500.0, max_kurtosis=15.0)
    assert not mask[2]
    assert len(kept) == 3
    assert len(kept_labels) == 3


def test_preprocess_recording_produces_normalized_windows():
    fs = 256.0
    t = np.arange(int(16 * fs)) / fs
    sig = 20.0 * np.sin(2 * np.pi * 10.0 * t)
    signals = np.tile(sig, (19, 1)).astype(np.float32)

    filtered = notch_filter(bandpass_filter(signals, fs=fs), fs=fs)
    assert filtered.shape == signals.shape

    windows, labels = preprocess_recording(
        signals,
        seizure_intervals_sec=[(4.0, 10.0)],
        fs=fs,
        window_sec=4.0,
        stride_sec=2.0,
    )
    assert windows.ndim == 3
    assert windows.shape[1] == 19
    assert set(labels.tolist()).issubset({0, 1})
    normed = zscore_normalize(windows)
    assert np.allclose(np.mean(normed, axis=-1), 0.0, atol=1e-4)
