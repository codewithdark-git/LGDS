"""f_theta: recursive transition block (PDF Sec 5.2, Eq. 7).

z_t = sigma(W2 @ sigma(W1 @ [z_{t-1}; x] + b1) + b2)

  W1: R^{4096 x 2048}, b1: R^4096     (concat input dim = 2*d_z = 2048)
  W2: R^{1024 x 4096}, b2: R^1024
  params = 12,588,032 exactly
"""
from __future__ import annotations

import torch
from torch import nn


class RecursiveBlock(nn.Module):
    def __init__(self, d_z: int, hidden_expansion: int):
        super().__init__()
        self.d_z = d_z
        self.hidden_expansion = hidden_expansion
        self.net = nn.Sequential(
            nn.Linear(2 * d_z, hidden_expansion),
            nn.ReLU(),
            nn.Linear(hidden_expansion, d_z),
            nn.ReLU(),
        )

    def forward(self, z: torch.Tensor, x_latent: torch.Tensor) -> torch.Tensor:
        """z: (B, d_z); x_latent: (B, d_z) -> next latent state (B, d_z)."""
        zx = torch.cat([z, x_latent], dim=-1)
        return self.net(zx)
