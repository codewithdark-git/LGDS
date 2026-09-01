"""HRM-style hierarchical recursive block for Condition B (confirmatory only).

Two-timescale coupling per HRM (arXiv:2506.21734) as summarized in lgds.pdf
Sec 2.1: a slow high-level module h and a fast low-level module l. The high-level
state is updated every ``tau`` steps; the low-level state every step. The packed
latent state is [z_high | z_low] concatenated, projected back to d_z by the
combine map so the rest of the stack (decode head etc.) is unchanged.

Condition B is a confirmatory replication of the flat-vs-hierarchical result
under the new loss, NOT a novel claim; logs must label it as such.
"""
from __future__ import annotations

import torch
from torch import nn


class HRMBlock(nn.Module):
    def __init__(self, d_z: int, hidden_expansion: int, tau: int = 2):
        super().__init__()
        self.d_z = d_z
        self.tau = tau
        self.d_high = d_z // 2
        self.d_low = d_z - self.d_high
        self.high = nn.Sequential(
            nn.Linear(self.d_high + d_z, hidden_expansion),
            nn.ReLU(),
            nn.Linear(hidden_expansion, self.d_high),
            nn.ReLU(),
        )
        self.low = nn.Sequential(
            nn.Linear(self.d_low + self.d_high + d_z, hidden_expansion),
            nn.ReLU(),
            nn.Linear(hidden_expansion, self.d_low),
            nn.ReLU(),
        )
        self.combine = nn.Linear(self.d_high + self.d_low, d_z)

    def forward(self, z: torch.Tensor, x_latent: torch.Tensor, step: int) -> torch.Tensor:
        """z: packed (B, d_z); x_latent: (B, d_z); step: 1-based recursion index."""
        z_high, z_low = z.split([self.d_high, self.d_low], dim=-1)
        if step % self.tau == 0:
            z_high = self.high(torch.cat([z_high, x_latent], dim=-1))
        z_low = self.low(torch.cat([z_low, z_high.detach(), x_latent], dim=-1))
        return self.combine(torch.cat([z_high, z_low], dim=-1))
