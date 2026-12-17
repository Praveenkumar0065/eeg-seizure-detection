"""
Stage 2 Future Extension Stub: Multi-View EEG Learning & Seizure Localization.

NOTE: Per the frozen Stage 1 experimental design, this module is a planned
post-Stage-1 extension and must NOT replace Stage 1 validation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiViewSeizureLocalizerStub(nn.Module):
    """
    Planned Stage 2 architecture combining temporal-waveform, spectral-topomap,
    and channel-attention localization heads.
    """

    def __init__(self, num_channels: int = 19) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.channel_attention = nn.Linear(num_channels, num_channels)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(
            "Stage 2 multi-view seizure localization is reserved for post-Stage-1 research."
        )
