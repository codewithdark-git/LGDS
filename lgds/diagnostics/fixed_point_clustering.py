"""Diagnostic 4.1(b): trajectory clustering to detect multiple fixed-point basins.

PDF Sec 4.5 / Sec 2.2 (citing Ren & Liu, arXiv:2601.10679): trained recursive
models can exhibit multiple coexisting fixed points, selecting one during
inference and occasionally remaining trapped in a poor one. If multiple basins
are found, Theorem 4.2 does not describe the trained system and any report must
say so.

Implementation: for each input x, run the recursion from several perturbed
initial states (seeds) and collect the final states z_T. Two final states are
placed in the same basin if their pairwise distance is below a threshold tau
(relative to the observed scale). The number of connected components is the basin
count; inputs with more than one basin indicate multiple fixed points.
"""
from __future__ import annotations

import torch

DEFAULT_SEEDS = 8
DEFAULT_PERTURBATION = 1e-1
DEFAULT_TAU_FACTOR = 0.5  # tau = factor * median pairwise distance


@torch.no_grad()
def _basin_count(final_states: torch.Tensor, tau: float) -> int:
    """Connected components of the pairwise-distance graph below tau."""
    n = final_states.shape[0]
    if n <= 1:
        return 1
    d = torch.cdist(final_states, final_states)
    adj = (d < tau) & (d > 0)
    seen = set()
    components = 0
    for i in range(n):
        if i in seen:
            continue
        components += 1
        stack = [i]
        seen.add(i)
        while stack:
            cur = stack.pop()
            for j in range(n):
                if j not in seen and adj[cur, j]:
                    seen.add(j)
                    stack.append(j)
    return components


@torch.no_grad()
def fixed_point_clustering(
    stack,
    x_pooled: torch.Tensor,
    t_max: int,
    n_seeds: int = DEFAULT_SEEDS,
    perturbation: float = DEFAULT_PERTURBATION,
    tau_factor: float = DEFAULT_TAU_FACTOR,
) -> dict:
    """Run the recursion from perturbed initial states and count basins.

    Returns per-input basin counts, the fraction of inputs with multiple basins,
    and tau used. Multiple basins -> Theorem 4.2's uniqueness does not describe
    the trained system (must be reported as such).
    """
    stack.eval()
    x_latent = stack.init_projection.project(x_pooled)
    B = x_pooled.shape[0]
    z0 = stack.init_projection.init_state(x_latent)  # (B, d_z)

    all_final = []
    for s in range(n_seeds):
        noise = (torch.randn_like(z0) * perturbation) if s > 0 else torch.zeros_like(z0)
        z = z0 + noise
        for _ in range(t_max):
            z = stack.recursive_block(z, x_latent)
        all_final.append(z)
    finals = torch.stack(all_final, dim=1)  # (B, n_seeds, d_z)

    basin_counts = []
    taus = []
    for b in range(B):
        states = finals[b]
        dists = torch.cdist(states, states)
        off = dists[dists > 0]
        tau = off.median().item() * tau_factor if off.numel() else 0.0
        taus.append(tau)
        basin_counts.append(_basin_count(states, tau))

    frac_multi = sum(1 for c in basin_counts if c > 1) / B
    return {
        "basin_counts": basin_counts,
        "frac_inputs_with_multiple_basins": float(frac_multi),
        "tau_factor": tau_factor,
        "n_seeds": n_seeds,
        "t_max": t_max,
        "citation": "Ren & Liu, 'Are Your Reasoning Models Reasoning or Guessing?' arXiv:2601.10679",
        "diagnostic_4_1b_passes": float(frac_multi) == 0.0,
    }
