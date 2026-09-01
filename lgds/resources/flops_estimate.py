"""FLOPs estimate for training (PDF Sec 8.2, Eq. 15-16).

C_example(T) = 2*N_backbone + 6*T*N_new, evaluated as a function of T so it can be
checked at every T in {1..8} rather than only at the PDF's illustrative T=6.

ESTIMATE, not exact: it rests on Assumption 8.1 (2N per-token forward, 6N
forward+backward) and is a lower bound, not a schedule (Risk 8.1). The profiling
run (resources/profile_run.py) is required before any budget is committed.
"""
from __future__ import annotations

N_BACKBONE = 1.7e9
N_NEW = 40_926_208

# Illustrative instantiation in the PDF (Eq. 16): T = 6.
ILLUSTRATIVE_T = 6
ILLUSTRATIVE_C_EXAMPLE = 4.873e9


def c_example(T: int, n_backbone: float = N_BACKBONE, n_new: float = N_NEW) -> float:
    """Per-example FLOPs for recursion depth T (Eq. 15)."""
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    return 2 * n_backbone + 6 * T * n_new


def flops_by_depth(t_range: range = range(1, 9)) -> dict[int, float]:
    """C_example evaluated at every T in the sweep range {1..8}."""
    return {T: c_example(T) for T in t_range}


def total_flops(d_exposures: float, T: int, n_backbone: float = N_BACKBONE,
                n_new: float = N_NEW) -> float:
    """Total training FLOPs for a given number of training exposures D (Table 5)."""
    return d_exposures * c_example(T, n_backbone, n_new)


def gpu_time_hours(d_exposures: float, T: int, peak_flops: float = 312e12,
                   mfu: float = 0.25) -> float:
    """Wall-clock GPU-hours: D*C_example(T) / (peak * MFU), per Table 5."""
    return total_flops(d_exposures, T) / (peak_flops * mfu) / 3600.0
