"""LGDS trainable stack: phi (init) + f (recursive block) + g (decode head).

Encodes a pooled backbone representation into the shared latent space, recurses
for T steps, and decodes every step with g_theta.

Detached-gradient recursion (PDF Def 3.1, Propositions 4.3/4.4)
---------------------------------------------------------------
The recursion-state input to f_theta is detached at every step except the first
(z0 from phi_theta is a genuine input, so phi_theta and W_proj remain trainable),
which removes the product of Jacobians across recursion steps and hence the
L^k exponential gradient-decay term. x_latent is treated as a constant input to
f_theta (detached) since the proposal treats x as an input obtained from the
(frozen) backbone. ``detach_inputs=False`` recovers the full-backpropagation
regime of Proposition 4.3 for comparison.
"""
from __future__ import annotations

import torch
from torch import nn

from .decode_head import DecodeHead
from .init_projection import InitProjection
from .recursive_block import RecursiveBlock


class LGDSStack(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_z: int = 1024,
        hidden_expansion: int = 4096,
        l_max: int = 16,
        vocab_size: int = 8192,
        detach_inputs: bool = True,
    ):
        super().__init__()
        self.d_z = d_z
        self.l_max = l_max
        self.vocab_size = vocab_size
        self.detach_inputs = detach_inputs
        self.init_projection = InitProjection(d_z, d_model)
        self.recursive_block = RecursiveBlock(d_z, hidden_expansion)
        self.decode_head = DecodeHead(d_z, l_max, vocab_size)

    def forward(
        self, x_pooled: torch.Tensor, t_max: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Returns (z_trajectory, step_logits).

        z_trajectory: list of t_max+1 tensors (B, d_z); index 0 is z0 = phi_theta(x).
        step_logits:  list of t_max tensors (B, L_max, vocab), one per recursion step.
        """
        x_latent = self.init_projection.project(x_pooled)
        z = self.init_projection.init_state(x_latent)
        z_traj = [z]
        logits = []
        for step in range(1, t_max + 1):
            z_in = z.detach() if (self.detach_inputs and step > 1) else z
            z = self.recursive_block(z_in, x_latent.detach() if self.detach_inputs else x_latent)
            z_traj.append(z)
            logits.append(self.decode_head(z))
        return z_traj, logits
