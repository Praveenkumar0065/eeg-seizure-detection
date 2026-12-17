"""Frozen Stage 1 PyTorch Seizure Detection Model (1D-CNN + BiGRU)."""

from __future__ import annotations

import torch
import torch.nn as nn


class Stage1SeizureDetector(nn.Module):
    """
    Fixed Stage 1 spatio-temporal seizure detector for K selected EEG channels.

    Input shape: (batch, K, time_samples)
    Output: binary logits of shape (batch,)
    """

    def __init__(self, in_channels: int, hidden_dim: int = 64, dropout: float = 0.25) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")

        self.conv_encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=4),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=4),
            nn.Dropout(dropout),
        )
        self.temporal_rnn = nn.GRU(
            input_size=64,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, C, T), got shape {tuple(x.shape)}")
        feats = self.conv_encoder(x)  # (B, 64, T')
        seq = feats.transpose(1, 2)   # (B, T', 64)
        rnn_out, _ = self.temporal_rnn(seq)  # (B, T', 2*hidden_dim)
        pooled = torch.mean(rnn_out, dim=1)  # (B, 2*hidden_dim)
        logits = self.classifier(pooled).squeeze(-1)
        return logits
