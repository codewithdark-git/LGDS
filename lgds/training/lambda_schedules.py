"""Lambda schedules (PDF Sec 5.4, Eq. 11; prompt Sec 3 Table 8).

The general per-step weight mu_t is produced by one function, ``compute_mu_t``,
parameterized by the loss config. Every ablation condition is a config on top of
this single implementation -- there is no per-condition loss code path.

  * entropy: lambda_t = exp(gamma * H(r_t)) / sum_j exp(gamma * H(r_j))  (Eq. 11)
  * uniform: lambda_t = 1/T
  * cgar:    w_t = lambda_cgar^(t-1) / Z,  Z = sum_j lambda_cgar^(j-1)
  * zero:    mu_t = 0
  * single_step: mu_t = 0 except one designated t_dagger
  * rho_schedule: rho_t = (t-1)/(T-1) (rho_1 = 0, rho_T = 1); applied on top of
    another scheme (Condition A'). rho_t = 1 for all t reduces to Condition A.
"""
from __future__ import annotations

import torch


def entropy_lambda(entropies: torch.Tensor, gamma: float, T: int) -> torch.Tensor:
    """Softmax over the T step entropies with temperature gamma (Eq. 11).

    entropies: (B, T) tensor of H(r_t). Returns (B, T) lambda_t.
    """
    if gamma is None:
        raise ValueError("gamma must be supplied for mu_scheme=entropy (sweep parameter)")
    logits = gamma * entropies[:, :T]
    return torch.softmax(logits, dim=1)


def uniform_lambda(B: int, T: int, device: torch.device) -> torch.Tensor:
    return torch.full((B, T), 1.0 / T, device=device)


def cgar_weights(T: int, lambda_cgar: float, device: torch.device) -> torch.Tensor:
    """CGAR exponential-decay weights w_t = lambda_cgar^(t-1) / Z (PDF Sec 2.3).

    Named lambda_cgar (distinct from this proposal's per-step lambda_t) to avoid
    symbol collision (prompt Sec 3, Condition E).
    """
    if not 0.0 < lambda_cgar < 1.0:
        raise ValueError(f"lambda_cgar must be in (0, 1), got {lambda_cgar}")
    t = torch.arange(1, T + 1, device=device, dtype=torch.float32)
    w = lambda_cgar ** (t - 1)
    return w / w.sum()


def rho_ramp(T: int, device: torch.device) -> torch.Tensor:
    """rho_t = (t-1)/(T-1): rho_1 = 0, rho_T = 1, monotonic increasing."""
    if T <= 1:
        return torch.ones((1,), device=device)
    return torch.arange(T, device=device, dtype=torch.float32) / (T - 1)


def compute_mu_t(
    mu_scheme: str,
    T: int,
    entropies: torch.Tensor | None = None,
    gamma: float | None = None,
    lambda_cgar: float | None = None,
    t_dagger: int | None = None,
    rho_schedule: str | None = None,
) -> torch.Tensor:
    """Per-step weights mu_t in (B, T).

    ``entropies`` is (B, T_orig); only the first T columns are used. ``rho_schedule``
    (Condition A') multiplies whatever scheme is selected.
    """
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    if mu_scheme == "entropy":
        if entropies is None:
            raise ValueError("entropies required for mu_scheme=entropy")
        mu = entropy_lambda(entropies, gamma, T)
    elif mu_scheme == "uniform":
        mu = uniform_lambda(1, T, device=entropies.device if entropies is not None else torch.device("cpu"))
        mu = mu.expand(entropies.shape[0], T) if entropies is not None else mu
    elif mu_scheme == "cgar":
        w = cgar_weights(T, lambda_cgar, device=entropies.device if entropies is not None else torch.device("cpu"))
        mu = w.expand(entropies.shape[0], T) if entropies is not None else w
    elif mu_scheme == "zero":
        mu = torch.zeros((1, T), device=entropies.device if entropies is not None else torch.device("cpu"))
        mu = mu.expand(entropies.shape[0], T) if entropies is not None else mu
    elif mu_scheme == "single_step":
        if t_dagger is None:
            t_dagger = (T + 1) // 2  # ceil(T/2)
        if not 1 <= t_dagger <= T:
            raise ValueError(f"t_dagger must be in [1, T], got {t_dagger}")
        B = entropies.shape[0] if entropies is not None else 1
        mu = torch.zeros((B, T), device=entropies.device if entropies is not None else torch.device("cpu"))
        mu[:, t_dagger - 1] = 1.0
    else:
        raise ValueError(f"unknown mu_scheme {mu_scheme!r}")

    if rho_schedule == "ramp":
        rho = rho_ramp(T, device=mu.device).unsqueeze(0)
        mu = mu * rho
    elif rho_schedule == "constant":
        pass  # rho_t = 1 for all t: reduces exactly to the underlying scheme (A)
    elif rho_schedule is not None:
        raise ValueError(f"unknown rho_schedule {rho_schedule!r}")
    return mu
