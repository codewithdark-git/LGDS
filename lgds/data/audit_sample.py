"""Human-audit sampling (PDF Sec 6.4, prompt Sec 4 step 3).

A 5% random sample of retained traces is exported to a reviewable file before
large-scale training. Implemented as a sampling + export step, not a TODO.
"""
from __future__ import annotations

import json
import random
import time

DEFAULT_AUDIT_FRACTION = 0.05  # PDF Sec 6.4: five-percent random sample


def sample_audit(
    records: list[dict],
    fraction: float = DEFAULT_AUDIT_FRACTION,
    seed: int = 0,
    out_path: str | None = None,
) -> list[dict]:
    """Sample a fraction of retained records for human audit.

    Deterministic for a given seed. If ``out_path`` is given, writes a
    human-readable JSONL (one record per line) suitable for review.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    rng = random.Random(seed)
    sample = rng.sample(records, k=max(1, round(len(records) * fraction)))
    if out_path is not None:
        payload = {
            "audited_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "fraction": fraction,
            "seed": seed,
            "n_sampled": len(sample),
            "n_total": len(records),
        }
        with open(out_path, "w") as f:
            for rec in sample:
                row = {
                    "id": rec["id"],
                    "domain": rec["domain"],
                    "problem": rec["problem"],
                    "final_answer": rec["final_answer"],
                    "steps": [s["text"] for s in rec.get("steps", [])],
                    "entropies": rec.get("entropies", []),
                }
                f.write(json.dumps({"__meta": payload} if not row else row) + "\n")
    return sample
