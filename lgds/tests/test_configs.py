"""Config loading tests: every condition loads from one code path and expands
group conditions (E) into individual runs."""
from __future__ import annotations

import pytest

import os

from lgds.config import (
    CONDITION_NAMES,
    CONFIGS_DIR,
    load_architecture,
    load_condition,
    load_resource_assumptions,
    validate_loss_config,
)


def test_all_conditions_load_as_runs():
    for name in CONDITION_NAMES:
        runs = load_condition(name)
        assert len(runs) >= 1
        for run in runs:
            assert run["condition"] == name
            assert "loss" in run
            validate_loss_config(run["loss"])


def test_condition_e_expands_to_three_runs():
    runs = load_condition("E")
    ids = [r["run_id"] for r in runs]
    assert ids == ["E_uniform", "E_entropy", "E_cgar"]
    schemes = [r["loss"]["mu_scheme"] for r in runs]
    assert schemes == ["uniform", "entropy", "cgar"]


def test_condition_a_has_entropy_mu_and_teacher_source():
    (run,) = load_condition("A")
    assert run["loss"]["mu_scheme"] == "entropy"
    assert run["loss"]["r_source"] == "teacher"


def test_condition_a_prime_ramps_rho():
    (run,) = load_condition("Aprime")
    assert run["loss"]["rho_schedule"] == "ramp"


def test_condition_cprime_uses_shuffled_targets():
    (run,) = load_condition("Cprime")
    assert run["loss"]["r_source"] == "shuffled"
    assert run["loss"]["mu_scheme"] == "entropy"


def test_architecture_dimensions():
    arch = load_architecture()
    assert arch["latent"]["d_z"] == 1024
    assert arch["recursive_block"]["hidden_expansion"] == 4096
    assert arch["decode_head"]["l_max"] == 16
    assert arch["decode_head"]["vocab_size"] == 8192
    assert arch["total_trainable_params_at_d_model_2048"] == 40_926_208
    assert arch["backbone"]["mode"] == "frozen"


def test_resource_assumptions_are_tagged():
    ra = load_resource_assumptions()
    path = os.path.join(CONFIGS_DIR, "resource_assumptions.yaml")
    with open(path) as f:
        text = f.read()
    assert "# ASSUMED" in text and "# MEASURED" in text
    assert ra["profile"]["measured_mfu"] is None
