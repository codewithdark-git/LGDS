"""Diagnostic 4.1(a): empirical local Lipschitz constant of f_theta(·, x).

PDF Sec 4.5: after training, and before any convergence claim, estimate the local
Lipschitz constant of f_theta(·, x) by finite-difference perturbation along the
empirical trajectory {z_t} for a held-out sample of inputs.

Implementation: for each sampled trajectory point z_t, perturb it by epsilon along
several random unit directions u and measure
    || f_theta(z_t + eps*u, x) - f_theta(z_t, x) ||_2 / eps .
The empirical Lipschitz estimate is the max over directions, steps, and samples
(the value relevant to Assumption 4.1, which needs a bound L < 1 on B).
"""
from __future__ import annotations

import torch

DEFAULT_EPS = 1e-2
DEFAULT_DIRECTIONS = 8
DEFAULT_STEPS_TO_PROBE = 3  # probe steps {1, 2, 3} along the trajectory


@torch.no_grad()
def estimate_local_lipschitz(
    stack,
    x_pooled: torch.Tensor,
    t_max: int,
    eps: float = DEFAULT_EPS,
    n_directions: int = DEFAULT_DIRECTIONS,
    probe_steps: int = DEFAULT_STEPS_TO_PROBE,
) -> dict:
    """Return the empirical local Lipschitz estimate and per-sample details.

    stack: LGDSStack with detach off is not required; we only run the forward
    transition on manually perturbed states.
    """
    stack.eval()
    x_latent = stack.init_projection.project(x_pooled)
    z = stack.init_projection.init_state(x_latent)
    z_traj = [z]
    for step in range(1, t_max + 1):
        z = stack.recursive_block(z, x_latent)
        z_traj.append(z)

    ratios = []
    per_step = {}
    B = x_pooled.shape[0]
    for t in range(1, min(probe_steps, t_max) + 1):
        zt = z_traj[t]
        step_max = 0.0
        for _ in range(n_directions):
            u = torch.randn_like(zt)
            u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            f_z = stack.recursive_block(zt, x_latent)
            f_z_pert = stack.recursive_block(zt + eps * u, x_latent)
            ratio = (f_z_pert - f_z).norm(dim=-1) / eps  # (B,)
            step_max = max(step_max, ratio.max().item())
            ratios.append(ratio)
        per_step[t] = step_max

    all_ratios = torch.cat(ratios).reshape(B, n_directions, -1)
    L_estimate = float(all_ratios.max())
    return {
        "lipschitz_estimate": L_estimate,
        "per_step_max": per_step,
        "per_sample_mean": float(all_ratios.mean(dim=(1, 2)).mean()),
        "assumption_4_1_supported": L_estimate < 1.0,
        "eps": eps,
        "n_directions": n_directions,
        "probe_steps": probe_steps,
    }
