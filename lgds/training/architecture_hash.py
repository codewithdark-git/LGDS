"""Compute stable architecture hash for checkpoint compatibility."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from lgds.config import load_architecture, load_condition


def _filter_loss_config(loss: dict[str, Any]) -> dict[str, Any]:
    """Extract only the loss fields that affect architecture/computation."""
    relevant_keys = (
        "mu_scheme",
        "r_source",
        "rho_schedule",
        "gamma",
        "lambda_cgar",
        "t_dagger",
        "align_metric",
        "final_loss_every_step",
    )
    return {k: loss.get(k) for k in relevant_keys}


def compute_architecture_hash(condition: str, d_model: int) -> str:
    """Deterministic hash of all architecture-defining config.

    Args:
        condition: Ablation condition name (A, Aprime, B, C, Cprime, D, E)
        d_model: Backbone model dimension (read from Qwen3 config at runtime)

    Returns:
        16-character hex string (truncated SHA256)
    """
    arch = load_architecture()
    cond_runs = load_condition(condition)
    # Use first run's loss config (all runs share architecture)
    loss_cfg = cond_runs[0]["loss"]

    payload = {
        "d_z": arch["latent"]["d_z"],
        "d_model": d_model,
        "hidden_expansion": arch["recursive_block"]["hidden_expansion"],
        "l_max": arch["decode_head"]["l_max"],
        "vocab_size": arch["decode_head"]["vocab_size"],
        "detached_gradients": arch.get("detached_gradients", True),
        "loss": _filter_loss_config(loss_cfg),
    }

    # Sort keys for determinism, compact JSON
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()[:16]


def verify_checkpoint_compatibility(ckpt_hash: str, expected_hash: str) -> tuple[bool, str]:
    """Verify checkpoint architecture matches current config.

    Args:
        ckpt_hash: Architecture hash stored in checkpoint
        expected_hash: Current computed architecture hash

    Returns:
        (compatible, message)
    """
    if not ckpt_hash:
        return False, "Checkpoint missing architecture_hash"
    if ckpt_hash == expected_hash:
        return True, "Architecture matches"
    return False, (
        f"Architecture mismatch: checkpoint={ckpt_hash[:8]} "
        f"expected={expected_hash[:8]} (full: checkpoint={ckpt_hash} expected={expected_hash})"
    )