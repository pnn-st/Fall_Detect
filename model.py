"""
Temporal Sequence Models for Fall & Accident Detection.
Default architecture: FallNet (1D-CNN + Bi-GRU + Temporal Attention Pooling)
Also supports Bi-LSTM and pure TCN via --arch argument.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalAttentionPool(nn.Module):
    """Learns to weight frames in the sliding window (e.g. peak drop/impact frames)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        scores = self.attn(x)  # (B, T, 1)
        weights = torch.softmax(scores, dim=1)
        return (x * weights).sum(dim=1)  # (B, D)


class FallNet(nn.Module):
    """
    Hybrid 1D-CNN + Bidirectional GRU/LSTM + Temporal Attention for Fall Detection.
    Input:  (B, T, F)
    Output: (B,) raw logits for BCEWithLogitsLoss
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        arch: str = "cnn_gru",
        dropout: float = 0.3,
    ):
        super().__init__()
        self.arch = arch
        self.input_norm = nn.LayerNorm(input_dim)

        # Local temporal feature extractor (captures short-term velocity/angle bursts)
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        if arch == "cnn_gru":
            self.rnn = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout * 0.7,
            )
            pool_dim = hidden_dim * 2
        elif arch == "bilstm":
            self.rnn = nn.LSTM(
                hidden_dim,
                hidden_dim,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout * 0.7,
            )
            pool_dim = hidden_dim * 2
        elif arch == "tcn":
            self.rnn = nn.Sequential(
                nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=2, dilation=2),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
                nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=3, padding=4, dilation=4),
                nn.BatchNorm1d(hidden_dim * 2),
                nn.GELU(),
            )
            pool_dim = hidden_dim * 2
        else:
            raise ValueError(f"Unknown arch '{arch}'. Choose from: cnn_gru, bilstm, tcn")

        self.attn_pool = TemporalAttentionPool(pool_dim)
        self.head = nn.Sequential(
            nn.Linear(pool_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        x = self.input_norm(x)
        x = x.transpose(1, 2)  # (B, F, T)
        x = self.conv(x)       # (B, H, T)

        if self.arch == "tcn":
            x = self.rnn(x)        # (B, 2H, T)
            seq_out = x.transpose(1, 2)  # (B, T, 2H)
        else:
            x = x.transpose(1, 2)  # (B, T, H)
            seq_out, _ = self.rnn(x)     # (B, T, 2H)

        # Combine temporal attention pooling + last-frame summary (emphasizes end-of-window state)
        attn_feat = self.attn_pool(seq_out)
        last_feat = seq_out[:, -1, :]
        combined = torch.cat([attn_feat, last_feat], dim=1)
        logits = self.head(combined).squeeze(-1)
        return logits


def build_model(
    input_dim: int,
    hidden_dim: int = 64,
    arch: str = "cnn_gru",
    dropout: float = 0.3,
) -> FallNet:
    return FallNet(input_dim=input_dim, hidden_dim=hidden_dim, arch=arch, dropout=dropout)
