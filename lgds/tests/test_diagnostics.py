"""Diagnostics and go/no-go tests (PDF Sec 4.5, Sec 6.6; prompt Sec 5)."""
from __future__ import annotations

import json

import torch

from lgds.diagnostics.fixed_point_clustering import fixed_point_clustering
from lgds.diagnostics.go_no_go import go_no_go
from lgds.diagnostics.lipschitz_estimate import estimate_local_lipschitz
from lgds.models.lgds_stack import LGDSStack


def _small_stack():
    return LGDSStack(d_model=16, d_z=8, hidden_expansion=16, l_max=4, vocab_size=32)


def test_lipschitz_estimate_runs_and_reports():
    torch.manual_seed(0)
    stack = _small_stack()
    x = torch.randn(4, 16)
    res = estimate_local_lipschitz(stack, x, t_max=4, eps=1e-2, n_directions=4)
    assert res["lipschitz_estimate"] >= 0
    assert set(res["per_step_max"]) == {1, 2, 3}
    assert isinstance(res["assumption_4_1_supported"], bool)


def test_fixed_point_clustering_runs():
    torch.manual_seed(0)
    stack = _small_stack()
    x = torch.randn(4, 16)
    res = fixed_point_clustering(stack, x, t_max=4, n_seeds=6)
    assert len(res["basin_counts"]) == 4
    assert 0.0 <= res["frac_inputs_with_multiple_basins"] <= 1.0
    assert "arXiv:2601.10679" in res["citation"]


def test_go_no_go_pass_when_a_separates():
    results = {
        "A": {"gsm8k": [0.60, 0.62, 0.61], "math": [0.30, 0.32, 0.31]},
        "Aprime": {"gsm8k": [0.58, 0.57, 0.59], "math": [0.29, 0.28, 0.30]},
        "Cprime": {"gsm8k": [0.50, 0.51, 0.49], "math": [0.20, 0.21, 0.19]},
    }
    report = go_no_go(results)
    assert report["pass"] is True
    assert report["domains"]["gsm8k"]["A_separates"] is True


def test_go_no_go_fail_when_no_separation():
    results = {
        "A": {"gsm8k": [0.50, 0.51, 0.50], "math": [0.20, 0.20, 0.21]},
        "Aprime": {"gsm8k": [0.50, 0.49, 0.51], "math": [0.21, 0.20, 0.20]},
        "Cprime": {"gsm8k": [0.50, 0.51, 0.50], "math": [0.20, 0.21, 0.20]},
    }
    report = go_no_go(results)
    assert report["pass"] is False
    assert "NOT supported" in report["statement"]


def test_go_no_go_missing_domain_reported_not_crashed():
    results = {
        "A": {"gsm8k": [0.6, 0.6, 0.6]},
        "Aprime": {"gsm8k": [0.6, 0.6, 0.6]},
        "Cprime": {"gsm8k": [0.5, 0.5, 0.5]},
    }
    report = go_no_go(results)
    assert "error" in report["domains"]["math"]


def test_go_no_go_threshold_modes_differ():
    results = {
        "A": {"gsm8k": [0.60, 0.60, 0.60]},
        "Cprime": {"gsm8k": [0.50, 0.54, 0.46]},
    }
    r_std = go_no_go(results, threshold_mode="std")
    r_var = go_no_go(results, threshold_mode="variance")
    assert r_std["domains"]["gsm8k"]["threshold"] > r_var["domains"]["gsm8k"]["threshold"]
