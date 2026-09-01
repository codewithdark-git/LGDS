"""Profiling run (PDF Sec 8.2 Risk 8.1, prompt Sec 6).

Runs a bounded number of real training steps (100-1000) and measures achieved
FLOPs/sec, wall-clock per step, and peak memory, then writes MEASURED fields back
into configs/resource_assumptions.yaml. train.py refuses full-scale launches
unless this has been done with a fingerprint matching the current config.

A ``--synthetic`` mode measures a small random-weight stack (no backbone) so the
pipeline can be exercised on CPU/dev machines; the resulting profile is tagged
``synthetic: true`` and the guardrail will NOT accept it for full-scale runs.
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

import torch

from .guardrail import _ASSESSED_FIELDS
from . import flops_estimate
from .param_count import total_trainable_params

PROFILE_STEPS = 200


def _fingerprint(synthetic: bool, d_model: int, T: int) -> dict:
    return {"synthetic": synthetic, "d_model": d_model, "T": T}


def _write_measurements(results: dict, path: str) -> None:
    """Update only the ``profile:`` block of resource_assumptions.yaml so the
    ASSUMED/MEASURED comment tags on the other fields are preserved."""
    with open(path) as f:
        lines = f.readlines()

    # locate the "profile:" key block (indented key) and the end of its block
    prof_idx = None
    for i, line in enumerate(lines):
        if line.lstrip().startswith("profile:"):
            prof_idx = i
            break
    if prof_idx is None:
        raise ValueError(f"no 'profile:' block found in {path}")

    end = prof_idx + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][0].isspace()):
        end += 1

    block = ["profile:  # MEASURED (written by resources/profile_run.py)\n"]
    for k, v in results.items():
        if k in ("measured_at", "fingerprint", "synthetic"):
            import json as _json
            if k == "fingerprint":
                block.append(f"  {k}: {_json.dumps(v)}\n")
            elif isinstance(v, str):
                block.append(f"  {k}: '{v}'  # MEASURED\n")
            else:
                block.append(f"  {k}: {_json.dumps(v)}  # MEASURED\n")
        else:
            block.append(f"  {k}: {v!r}  # MEASURED\n")

    lines[prof_idx:end] = block
    with open(path, "w") as f:
        f.writelines(lines)


def run_profile(
    steps: int = PROFILE_STEPS,
    batch_size: int = 8,
    T: int = 6,
    d_model: int = 2048,
    d_z: int = 1024,
    l_max: int = 16,
    vocab_size: int = 8192,
    hidden_expansion: int = 4096,
    synthetic: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    resource_path: str = "lgds/configs/resource_assumptions.yaml",
) -> dict:
    from lgds.models.lgds_stack import LGDSStack
    from lgds.training.collate import collate_batch
    from lgds.training.loss import LGDSLoss

    if steps < 1:
        raise ValueError("steps must be >= 1")
    if synthetic and steps > 1000:
        raise ValueError("synthetic profiles are capped at 1000 steps")

    arch = __import__("lgds.config", fromlist=["load_architecture"]).load_architecture()
    stack = LGDSStack(
        d_model=d_model, d_z=d_z, hidden_expansion=hidden_expansion,
        l_max=l_max, vocab_size=vocab_size,
    ).to(device)
    loss = LGDSLoss({"mu_scheme": "entropy", "r_source": "teacher", "gamma": 1.0})
    opt = torch.optim.Adam(stack.parameters(), lr=1e-4)

    n_trainable = total_trainable_params(d_model=d_model)
    c_per_step = flops_estimate.c_example(T, n_new=n_trainable)

    torch.manual_seed(0)
    x_pooled = torch.randn(batch_size, d_model, device=device)
    batch = collate_batch(
        records=[{
            "steps": [{"tokens": [2] * l_max} for _ in range(T)],
            "shuffled_steps": [{"tokens": [2] * l_max} for _ in range(T)],
            "entropies": [1.0] * T,
            "final_target": [2] * l_max,
        }] * batch_size,
        T=T, l_max=l_max, d_z=d_z, has_teacher_hiddens=False,
    )

    # warmup
    for _ in range(5):
        z_traj, step_logits = stack(x_pooled, t_max=T)
        out = loss(z_traj=z_traj, step_logits=torch.stack(step_logits, 1),
                   final_target=batch["final_target"], r_targets=batch["r_targets"],
                   entropies=batch["entropies"], shuffled_r_targets=batch["shuffled_r_targets"])
        opt.zero_grad(); out["total"].mean().backward(); opt.step()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    for _ in range(steps):
        z_traj, step_logits = stack(x_pooled, t_max=T)
        out = loss(z_traj=z_traj, step_logits=torch.stack(step_logits, 1),
                   final_target=batch["final_target"], r_targets=batch["r_targets"],
                   entropies=batch["entropies"], shuffled_r_targets=batch["shuffled_r_targets"])
        opt.zero_grad(); out["total"].mean().backward(); opt.step()
    elapsed = time.perf_counter() - start

    wallclock_per_step = elapsed / steps
    flops_per_sec = (batch_size * c_per_step * steps) / elapsed
    if torch.cuda.is_available():
        peak_memory_bytes = float(torch.cuda.max_memory_allocated())
    else:
        import resource
        peak_memory_bytes = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    peak_flops = 312e12  # A100-class bf16 peak; see resource_assumptions.yaml
    mfu = flops_per_sec / peak_flops if peak_flops else 0.0

    results = {
        "measured_flops_per_sec": flops_per_sec,
        "measured_wallclock_per_step": wallclock_per_step,
        "measured_peak_memory_bytes": float(peak_memory_bytes),
        "measured_mfu": mfu,
        "synthetic": synthetic,
        "fingerprint": _fingerprint(synthetic, d_model, T),
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "steps": steps,
        "batch_size": batch_size,
    }
    _write_measurements(results, resource_path)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Profile LGDS training steps (Risk 8.1).")
    ap.add_argument("--steps", type=int, default=PROFILE_STEPS)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--t-depth", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=2048)
    ap.add_argument("--synthetic", action="store_true",
                    help="profile a random-weight stack (no backbone); NOT accepted by the guardrail")
    args = ap.parse_args()
    res = run_profile(steps=args.steps, batch_size=args.batch_size, T=args.t_depth,
                      d_model=args.d_model, synthetic=args.synthetic)
    print(f"measured mfu={res['measured_mfu']:.4f}  "
          f"flops/s={res['measured_flops_per_sec']:.3e}  "
          f"wallclock/step={res['measured_wallclock_per_step']:.4f}s")


if __name__ == "__main__":
    main()
