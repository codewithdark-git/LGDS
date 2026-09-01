"""Batch collation for training records (prompt Sec 4; training protocol Sec 6.3).

Records are fixed-depth batched at a chosen recursion depth T: only examples with
at least T teacher steps are used at depth T (short traces are excluded, not
fabricated), and the first T steps form the targets -- consistent with evaluation
that sweeps the fixed depth T in {1..8}.
"""
from __future__ import annotations

import torch

PAD_ID = 0


def filter_records_by_depth(records: list[dict], T: int) -> list[dict]:
    """Keep only records with at least T teacher steps."""
    return [r for r in records if len(r.get("steps", [])) >= T]


def collate_batch(
    records: list[dict],
    T: int,
    l_max: int,
    d_z: int,
    has_teacher_hiddens: bool,
) -> dict[str, torch.Tensor]:
    """Stack a batch of records into model inputs.

    Returns dict with:
      r_targets:          (B, T, L_max) teacher step targets
      shuffled_r_targets: (B, T, L_max) C' token-shuffled targets
      final_target:       (B, L_max)
      entropies:          (B, T) H(r_t)
      teacher_hiddens:    (B, T, d_z) or None
    """
    B = len(records)
    r_targets = torch.zeros(B, T, l_max, dtype=torch.long)
    shuffled = torch.zeros(B, T, l_max, dtype=torch.long)
    entropies = torch.zeros(B, T, dtype=torch.float32)
    for b, rec in enumerate(records):
        steps = rec["steps"][:T]
        sh_steps = rec.get("shuffled_steps", [])[:T]
        ent = rec.get("entropies", [0.0] * T)[:T]
        for t in range(T):
            r_targets[b, t] = torch.tensor(steps[t]["tokens"], dtype=torch.long)[:l_max]
            if t < len(sh_steps):
                shuffled[b, t] = torch.tensor(sh_steps[t]["tokens"], dtype=torch.long)[:l_max]
            else:
                shuffled[b, t] = r_targets[b, t]  # fallback (C' data not generated)
            entropies[b, t] = ent[t]
    final_target = torch.zeros(B, l_max, dtype=torch.long)
    for b, rec in enumerate(records):
        final_target[b] = torch.tensor(rec["final_target"], dtype=torch.long)[:l_max]

    batch = {
        "r_targets": r_targets,
        "shuffled_r_targets": shuffled,
        "final_target": final_target,
        "entropies": entropies,
        "teacher_hiddens": None,
    }
    if has_teacher_hiddens:
        th = torch.zeros(B, T, d_z, dtype=torch.float32)
        for b, rec in enumerate(records):
            hids = rec.get("teacher_hiddens", [])[:T]
            for t in range(T):
                if t < len(hids):
                    th[b, t] = torch.tensor(hids[t], dtype=torch.float32)
        batch["teacher_hiddens"] = th
    return batch
