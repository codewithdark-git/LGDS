"""THE single parameterized LGDS loss (PDF Sec 5.3, prompt Sec 3).

    L(theta; x, y, r) = l_final(y, y_hat) + sum_{t=1..T} mu_t * l_lang(g_theta(z_t), r_t)

Conditions A, A', B, C, C', D, E (PDF Table 4 / prompt Table 8) are expressed
entirely as config on top of this one implementation. There is no per-condition
loss code path: the condition config selects ``mu_scheme``, ``r_source``, and the
auxiliary fields (gamma, rho_schedule, t_dagger, align_metric, lambda_cgar).

Condition details implemented here:
  A   mu = entropy lambda_t, targets = teacher r_t
  A'  mu = rho_t * lambda_t (rho ramp); rho=1 reduces exactly to A
  B   same loss as A; the HRM block is a *model* choice, not a loss choice
  C   mu = 0, and l_final repeated at every step (deep supervision)
  C'  mu = entropy lambda_t, targets = token-shuffled r_t (length/freq matched)
  D   mu = 0 except t* = ceil(T/2), where l_lang is an L2/L1 distance vs a
      teacher hidden state (CODI-style soft alignment), not a cross-entropy
  E   three sub-runs of A: uniform / entropy / CGAR weights
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .lambda_schedules import compute_mu_t

PAD_ID = 0


def masked_token_ce(logits: torch.Tensor, targets: torch.Tensor,
                    ignore_index: int = PAD_ID) -> torch.Tensor:
    """Per-example masked cross-entropy.

    logits: (B, L, V); targets: (B, L). Returns (B,) mean CE over non-pad tokens.
    """
    loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=ignore_index,
                           reduction="none")  # (B, L)
    valid = (targets != ignore_index).float()
    denom = valid.sum(dim=-1).clamp(min=1.0)
    return (loss * valid).sum(dim=-1) / denom


def compute_lgds_loss(
    z_traj: torch.Tensor,
    step_logits: torch.Tensor,
    final_target: torch.Tensor,
    r_targets: torch.Tensor,
    entropies: torch.Tensor,
    loss_cfg: dict,
    shuffled_r_targets: torch.Tensor | None = None,
    teacher_hiddens: torch.Tensor | None = None,
    T: int | None = None,
) -> dict[str, torch.Tensor]:
    """Compute the unified LGDS loss.

    Args:
        z_traj: (B, T+1, d_z) latent trajectory, z_traj[:, 0] is z0.
        step_logits: (B, T, L_max, V) decode-head logits for steps 1..T.
        final_target: (B, L_max) restricted-vocab ids of the final answer y.
        r_targets: (B, T, L_max) teacher step targets r_1..r_T.
        entropies: (B, T) H(r_t) per step (estimated from 8 rollouts at data prep).
        loss_cfg: loss config dict from configs/conditions/*.yaml.
        shuffled_r_targets: (B, T, L_max) C' targets; used when r_source=shuffled.
        teacher_hiddens: (B, T, d_z) stored teacher hidden states; used when
            r_source=teacher_hidden (Condition D).
        T: actual recursion depth to use (defaults to step_logits.shape[1]).

    Returns dict with "total", "final_loss", "lang_loss", "mu".
    """
    cfg = loss_cfg
    T = T or step_logits.shape[1]
    B = step_logits.shape[0]
    if T > step_logits.shape[1]:
        raise ValueError(f"T={T} exceeds step_logits depth {step_logits.shape[1]}")
    step_logits = step_logits[:, :T]
    r_targets = r_targets[:, :T]
    entropies = entropies[:, :T]

    # --- per-step language cross-entropy against the selected target source ----
    if cfg["r_source"] == "shuffled":
        if shuffled_r_targets is None:
            raise ValueError("r_source=shuffled requires shuffled_r_targets (Condition C')")
        targets = shuffled_r_targets[:, :T]
    elif cfg["r_source"] == "teacher":
        targets = r_targets
    elif cfg["r_source"] == "final_label":
        targets = final_target.unsqueeze(1).expand(B, T, -1)  # deep supervision (C)
    elif cfg["r_source"] == "teacher_hidden":
        if teacher_hiddens is None:
            raise ValueError("r_source=teacher_hidden requires teacher_hiddens (Condition D)")
        targets = r_targets  # placeholder; overridden at t_dagger by the distance term
    else:
        raise ValueError(f"unknown r_source {cfg['r_source']!r}")

    lang_ce = torch.stack([
        masked_token_ce(step_logits[:, t], targets[:, t]) for t in range(T)
    ], dim=1)  # (B, T)

    # --- per-step weights mu_t from the single schedule function --------------
    mu = compute_mu_t(
        cfg["mu_scheme"], T, entropies=entropies, gamma=cfg.get("gamma"),
        lambda_cgar=cfg.get("lambda_cgar"), t_dagger=cfg.get("t_dagger"),
        rho_schedule=cfg.get("rho_schedule"),
    )  # (B, T)

    lang_term = (mu * lang_ce)

    # --- Condition D: replace the t_dagger CE with a soft alignment distance ----
    if cfg["r_source"] == "teacher_hidden":
        if teacher_hiddens is None:
            raise ValueError("Condition D requires teacher_hiddens")
        t_dagger = cfg.get("t_dagger") or (T + 1) // 2
        metric = cfg.get("align_metric", "l2")
        if metric == "l2":
            dist = torch.norm(z_traj[:, t_dagger] - teacher_hiddens[:, t_dagger - 1], dim=-1) ** 2
        elif metric == "l1":
            dist = torch.norm(z_traj[:, t_dagger] - teacher_hiddens[:, t_dagger - 1], dim=-1, p=1)
        else:
            raise ValueError(f"unknown align_metric {metric!r}")
        # mu at t_dagger is 1.0 by construction (mu_scheme=single_step); swap CE->dist.
        lang_term = lang_term.scatter(1, torch.tensor([[t_dagger - 1]] * B, device=lang_term.device),
                                      dist.unsqueeze(1))

    # --- final loss: always l_final(y, g(z_T)); Condition C repeats it per step --
    if cfg.get("final_loss_every_step"):
        final_loss = torch.stack([
            masked_token_ce(step_logits[:, t], final_target) for t in range(T)
        ], dim=1).mean(dim=1)
    else:
        final_loss = masked_token_ce(step_logits[:, -1], final_target)

    # Sum over steps (PDF Eq. 4: L = l_final + sum_t mu_t * l_lang_t).
    lang_loss = lang_term.sum(dim=1)
    total = final_loss + lang_loss
    return {
        "total": total,
        "final_loss": final_loss,
        "lang_loss": lang_loss,
        "mu": mu,
    }


class LGDSLoss(torch.nn.Module):
    """Thin module wrapper around compute_lgds_loss so the same loss is used by
    every condition with only a config difference."""

    def __init__(self, loss_cfg: dict):
        super().__init__()
        self.loss_cfg = loss_cfg

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        return compute_lgds_loss(loss_cfg=self.loss_cfg, **kwargs)
