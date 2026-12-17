"""Per-channel EEG feature extraction for channel ranking and selection."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import welch

FREQ_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}

FEATURE_NAMES_PER_CHANNEL: List[str] = [
    "mean",
    "std",
    "rms",
    "line_length",
    "zero_crossings",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "spectral_entropy",
]


def extract_channel_features(windows: np.ndarray, fs: float = 256.0) -> np.ndarray:
    """
    Extract time-domain and spectral features for each window and channel.

    Args:
        windows: Array of shape (N, C, W).
        fs: Sampling frequency in Hz.

    Returns:
        features: Array of shape (N, C, F) where F = len(FEATURE_NAMES_PER_CHANNEL).
    """
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, C, W), got {windows.shape}")

    n_win, n_ch, n_samp = windows.shape
    n_feat = len(FEATURE_NAMES_PER_CHANNEL)
    out = np.zeros((n_win, n_ch, n_feat), dtype=np.float32)
    if n_win == 0:
        return out

    # Time-domain features
    mean = np.mean(windows, axis=-1)
    std = np.std(windows, axis=-1)
    rms = np.sqrt(np.mean(windows ** 2, axis=-1))
    line_length = np.sum(np.abs(np.diff(windows, axis=-1)), axis=-1) / max(n_samp - 1, 1)
    zero_crossings = np.sum(np.diff(np.signbit(windows), axis=-1), axis=-1) / max(n_samp - 1, 1)

    # Spectral features via Welch PSD
    nperseg = min(n_samp, int(fs * 2))
    freqs, psd = welch(windows, fs=fs, nperseg=nperseg, axis=-1)
    total_power = np.sum(psd, axis=-1, keepdims=True) + 1e-12
    psd_norm = psd / total_power
    spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-12), axis=-1) / np.log2(psd.shape[-1] + 1e-12)

    out[..., 0] = mean
    out[..., 1] = std
    out[..., 2] = rms
    out[..., 3] = line_length
    out[..., 4] = zero_crossings

    for b_idx, (_, (f_low, f_high)) in enumerate(FREQ_BANDS.items()):
        band_mask = (freqs >= f_low) & (freqs < f_high)
        if np.any(band_mask):
            band_power = np.sum(psd[..., band_mask], axis=-1) / total_power[..., 0]
        else:
            band_power = np.zeros((n_win, n_ch), dtype=np.float32)
        out[..., 5 + b_idx] = band_power

    out[..., 10] = spectral_entropy
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
