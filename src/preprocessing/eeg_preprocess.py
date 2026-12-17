"""EEG preprocessing, filtering, artifact handling, and window segmentation."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from scipy.stats import kurtosis


def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 45.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter along the time axis (-1)."""
    nyq = 0.5 * fs
    low = max(low_hz / nyq, 1e-4)
    high = min(high_hz / nyq, 0.999)
    if low >= high:
        raise ValueError(f"Invalid bandpass range ({low_hz}, {high_hz}) for fs={fs}")
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal, axis=-1).astype(np.float32)


def notch_filter(
    signal: np.ndarray,
    fs: float,
    freq_hz: float = 60.0,
    quality_factor: float = 30.0,
) -> np.ndarray:
    """Apply zero-phase IIR notch filter to suppress power-line interference."""
    if freq_hz >= 0.5 * fs:
        return signal.astype(np.float32)
    b, a = iirnotch(w0=freq_hz / (0.5 * fs), Q=quality_factor)
    return filtfilt(b, a, signal, axis=-1).astype(np.float32)


def segment_windows(
    signal: np.ndarray,
    seizure_intervals_sec: list[tuple[float, float]],
    fs: float,
    window_sec: float = 4.0,
    stride_sec: float = 2.0,
    min_overlap_ratio: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slice continuous EEG (C, T) into fixed-length windows (N, C, W) with binary labels.
    """
    win_samples = int(round(window_sec * fs))
    stride_samples = int(round(stride_sec * fs))
    total_samples = signal.shape[-1]

    if total_samples < win_samples:
        return np.empty((0, signal.shape[0], win_samples), dtype=np.float32), np.empty((0,), dtype=np.int64)

    windows = []
    labels = []
    for start in range(0, total_samples - win_samples + 1, stride_samples):
        end = start + win_samples
        t_start = start / fs
        t_end = end / fs
        overlap = 0.0
        for s_start, s_end in seizure_intervals_sec:
            inter = max(0.0, min(t_end, s_end) - max(t_start, s_start))
            overlap += inter
        label = 1 if (overlap / window_sec) >= min_overlap_ratio else 0
        windows.append(signal[:, start:end])
        labels.append(label)

    return np.asarray(windows, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def reject_artifact_windows(
    windows: np.ndarray,
    labels: np.ndarray,
    max_abs_uv: float = 500.0,
    max_kurtosis: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Filter out high-amplitude or extreme-kurtosis artifact windows.

    Returns (clean_windows, clean_labels, kept_mask).
    """
    if len(windows) == 0:
        return windows, labels, np.zeros((0,), dtype=bool)

    max_amp = np.max(np.abs(windows), axis=(1, 2))
    # Compute kurtosis safely per window/channel; guard constant channels
    std = np.std(windows, axis=-1)
    safe_windows = np.where(std[..., None] < 1e-8, 0.0, windows)
    kurt = np.max(np.abs(kurtosis(safe_windows, axis=-1, fisher=True, nan_policy="omit")), axis=1)
    kurt = np.nan_to_num(kurt, nan=0.0)

    kept_mask = (max_amp <= max_abs_uv) & (kurt <= max_kurtosis)
    return windows[kept_mask], labels[kept_mask], kept_mask


def zscore_normalize(windows: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize each window & channel independently to zero mean and unit variance."""
    if len(windows) == 0:
        return windows
    mean = np.mean(windows, axis=-1, keepdims=True)
    std = np.std(windows, axis=-1, keepdims=True)
    return ((windows - mean) / np.maximum(std, eps)).astype(np.float32)


def preprocess_recording(
    signal: np.ndarray,
    seizure_intervals_sec: list[tuple[float, float]],
    fs: float,
    window_sec: float = 4.0,
    stride_sec: float = 2.0,
    bandpass_low_hz: float = 0.5,
    bandpass_high_hz: float = 45.0,
    notch_freq_hz: float = 60.0,
    max_abs_uv: float = 500.0,
    max_kurtosis: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Full preprocessing chain: bandpass -> notch -> segment -> artifact reject -> z-score."""
    filtered = bandpass_filter(signal, fs=fs, low_hz=bandpass_low_hz, high_hz=bandpass_high_hz)
    filtered = notch_filter(filtered, fs=fs, freq_hz=notch_freq_hz)
    windows, labels = segment_windows(
        filtered,
        seizure_intervals_sec=seizure_intervals_sec,
        fs=fs,
        window_sec=window_sec,
        stride_sec=stride_sec,
    )
    windows, labels, _ = reject_artifact_windows(
        windows, labels, max_abs_uv=max_abs_uv, max_kurtosis=max_kurtosis
    )
    windows = zscore_normalize(windows)
    return windows, labels
