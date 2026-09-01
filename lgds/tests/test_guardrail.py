"""Resource guardrail tests (prompt Sec 6, PDF Risk 8.1)."""
from __future__ import annotations

import time

import pytest

from lgds.resources.guardrail import check_full_run_allowed


def _assumptions(complete=True, synthetic=False, measured_at=None):
    prof = {"synthetic": synthetic, "fingerprint": {"d_model": 2048, "T": 6}}
    if complete:
        prof.update({
            "measured_mfu": 0.25,
            "measured_flops_per_sec": 1e15,
            "measured_wallclock_per_step": 0.1,
            "measured_peak_memory_bytes": 4e9,
            "measured_at": measured_at,
        })
    return {"profile": prof}


def test_small_run_always_allowed():
    ok, reason = check_full_run_allowed(_assumptions(complete=False), 500, "/nonexistent")
    assert ok and "small run" in reason


def test_full_run_refused_without_profile():
    ok, reason = check_full_run_allowed(_assumptions(complete=False), 5000, "/nonexistent")
    assert not ok and "no complete MEASURED profile" in reason


def test_full_run_refused_when_synthetic():
    ok, reason = check_full_run_allowed(_assumptions(synthetic=True), 5000, "/nonexistent")
    assert not ok and "synthetic" in reason


def test_full_run_refused_when_profile_older_than_config(tmp_path):
    cfg = tmp_path / "resource_assumptions.yaml"
    cfg.write_text("# ASSUMED\n")
    time.sleep(0.01)
    ra = _assumptions(measured_at="2020-01-01T00:00:00")
    ok, reason = check_full_run_allowed(ra, 5000, str(cfg))
    assert not ok and "older than" in reason


def test_full_run_refused_on_fingerprint_mismatch(tmp_path):
    cfg = tmp_path / "resource_assumptions.yaml"
    cfg.write_text("# ASSUMED\n")
    ra = _assumptions(measured_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    ra["profile"]["fingerprint"] = {"d_model": 4096, "T": 6}
    ok, reason = check_full_run_allowed(ra, 5000, str(cfg),
                                        expected_fingerprint={"d_model": 2048})
    assert not ok and "fingerprint mismatch" in reason


def test_full_run_allowed_with_current_matching_profile(tmp_path):
    cfg = tmp_path / "resource_assumptions.yaml"
    cfg.write_text("# ASSUMED\n")
    ra = _assumptions(measured_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    ok, reason = check_full_run_allowed(ra, 5000, str(cfg),
                                        expected_fingerprint={"d_model": 2048})
    assert ok and "MEASURED profile present and current" in reason
