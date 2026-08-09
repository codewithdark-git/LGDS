"""Configuration loading for the LGDS project.

Condition configs are plain YAML. The loader validates the schema and expands
group conditions (e.g. Condition E) into individual run configs so that every
ablation condition is produced by the same training code path, differing only in
its loss config (prompt ground rule 1).
"""
from __future__ import annotations

import os

import yaml

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(PACKAGE_DIR, "configs")
CONDITIONS_DIR = os.path.join(CONFIGS_DIR, "conditions")

CONDITION_NAMES = ("A", "Aprime", "B", "C", "Cprime", "D", "E")


def _load(path: str) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def load_architecture() -> dict:
    return _load(os.path.join(CONFIGS_DIR, "architecture.yaml"))


def load_resource_assumptions() -> dict:
    return _load(os.path.join(CONFIGS_DIR, "resource_assumptions.yaml"))


def load_condition(name: str) -> list[dict]:
    """Return a list of run-config dicts for a condition.

    Simple conditions return a single run. Group conditions (E) return one run
    per sub-run, each with a distinct ``run_id``.
    """
    if name not in CONDITION_NAMES:
        raise ValueError(f"unknown condition {name!r}; expected one of {CONDITION_NAMES}")
    cfg = _load(os.path.join(CONDITIONS_DIR, f"{name}.yaml"))
    runs = cfg.get("runs")
    if runs is not None:
        expanded = []
        for run in runs:
            merged = {k: v for k, v in cfg.items() if k != "runs"}
            merged["condition"] = name
            merged["run_id"] = run["id"]
            merged["loss"] = run["loss"]
            expanded.append(merged)
        return expanded
    cfg["run_id"] = cfg["condition"]
    return [cfg]


def validate_loss_config(loss: dict) -> None:
    """Minimal schema check so a bad config fails loudly at load time."""
    allowed_mu = {"entropy", "uniform", "cgar", "zero", "single_step"}
    allowed_r = {"teacher", "shuffled", "final_label", "teacher_hidden"}
    if loss.get("mu_scheme") not in allowed_mu:
        raise ValueError(f"mu_scheme must be one of {allowed_mu}, got {loss.get('mu_scheme')!r}")
    if loss.get("r_source") not in allowed_r:
        raise ValueError(f"r_source must be one of {allowed_r}, got {loss.get('r_source')!r}")
    if loss.get("rho_schedule") not in (None, "ramp", "constant"):
        raise ValueError(f"rho_schedule must be one of None/'ramp'/'constant', "
                         f"got {loss.get('rho_schedule')!r}")
    if loss.get("mu_scheme") == "cgar" and loss.get("lambda_cgar") is None:
        raise ValueError("lambda_cgar must be set for mu_scheme=cgar")
