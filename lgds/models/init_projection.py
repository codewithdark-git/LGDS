"""phi_theta and W_proj: backbone -> latent initialization (PDF Sec 5.2, Eq. 1 & 6).

Two linear maps:
  W_proj: R^{d_z x d_model} + b_proj   projects the pooled backbone representation
                                       into the shared latent space (d_z = 1024)
  W0:     R^{d_z x d_z} + b0           the initialization map phi_theta: X -> Z

params(W_proj) = d_z*d_model + d_z     (2,098,176 at d_model = 2048)
params(phi_theta) = d_z*d_z + d_z      (1,049,600)
"""
from __future__ import annotations

import torch
from torch import nn


class InitProjection(nn.Module):
    def __init__(self, d_z: int, d_model: int):
        super().__init__()
        self.d_z = d_z
        self.d_model = d_model
        self.proj = nn.Linear(d_model, d_z)  # W_proj
        self.w0 = nn.Linear(d_z, d_z)        # W0

    def project(self, x_pooled: torch.Tensor) -> torch.Tensor:
        """(B, d_model) -> (B, d_z) latent problem embedding via W_proj."""
        return self.proj(x_pooled)

    def init_state(self, x_latent: torch.Tensor) -> torch.Tensor:
        """(B, d_z) -> (B, d_z) initial recursive state z0 = phi_theta(x)."""
        return self.w0(x_latent)

    def forward(self, x_pooled: torch.Tensor) -> torch.Tensor:
        return self.init_state(self.project(x_pooled))
