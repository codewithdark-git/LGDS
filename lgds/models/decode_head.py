"""g_theta: step-indexed language decode head (PDF Sec 5.2, Eq. 8-9).

Fixed-length, non-autoregressive decode: an expansion maps z_t to L_max
position-specific hidden vectors, then a vocabulary projection shared across
positions maps each to a distribution over the restricted vocabulary
|Sigma| = 8192.

  W_e: R^{16384 x 1024}, b_e: R^16384   -> 16,793,600 params
  W_v: R^{8192 x 1024},  b_v: R^8192    ->  8,396,800 params
  total g_theta = 25,190,400 params exactly
"""
from __future__ import annotations

import torch
from torch import nn


class DecodeHead(nn.Module):
    def __init__(self, d_z: int, l_max: int, vocab_size: int):
        super().__init__()
        self.d_z = d_z
        self.l_max = l_max
        self.vocab_size = vocab_size
        self.expand = nn.Linear(d_z, l_max * d_z)  # W_e, b_e
        self.vocab = nn.Linear(d_z, vocab_size)    # W_v, b_v (shared across positions)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, d_z) -> logits (B, L_max, vocab_size)."""
        h = self.expand(z).view(-1, self.l_max, self.d_z)
        return self.vocab(h)
