"""Channel harmonization for heterogeneous TUSZ EEG montages."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np

CANONICAL_CHANNELS: List[str] = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ",
]

# Map 10-10 / alternative aliases to standard 10-20 canonical names
CHANNEL_ALIASES: Dict[str, str] = {
    "T7": "T3",
    "T8": "T4",
    "P7": "T5",
    "P8": "T6",
}


def normalize_channel_name(raw_name: str) -> str:
    """Normalize raw EDF/TUSZ channel labels (e.g., 'EEG FP1-REF') to canonical 10-20."""
    name = raw_name.strip().upper()
    name = re.sub(r"^EEG\s+", "", name)
    name = re.sub(r"-(REF|LE|AR|AVG)$", "", name)
    name = name.strip()
    return CHANNEL_ALIASES.get(name, name)


def harmonize_channels(
    signals: np.ndarray,
    raw_channel_names: List[str],
    target_channels: List[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map raw recording channels (C_raw, T) onto canonical channel order (C_target, T).

    Missing canonical channels are zero-filled and flagged in the boolean availability mask.
    """
    if signals.ndim != 2:
        raise ValueError(f"Expected 2D array (channels, samples), got shape {signals.shape}")

    target = target_channels or CANONICAL_CHANNELS
    num_samples = signals.shape[1]
    harmonized = np.zeros((len(target), num_samples), dtype=np.float32)
    available_mask = np.zeros(len(target), dtype=bool)

    normalized_lookup: Dict[str, int] = {}
    for idx, raw_name in enumerate(raw_channel_names):
        norm = normalize_channel_name(raw_name)
        if norm not in normalized_lookup:
            normalized_lookup[norm] = idx

    for target_idx, ch_name in enumerate(target):
        if ch_name in normalized_lookup:
            harmonized[target_idx] = signals[normalized_lookup[ch_name]].astype(np.float32)
            available_mask[target_idx] = True

    return harmonized, available_mask
