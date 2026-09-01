"""Resource guardrail (prompt Sec 6; operationalizes Risk 8.1).

train.py must refuse a full-scale launch (above a small step threshold) unless
resource_assumptions.yaml shows a MEASURED MFU from a profiling run that is:
  * not synthetic,
  * recorded after the current config was last modified, and
  * produced under a matching config fingerprint (backbone/d_model/depth).
This makes "the FLOPs estimate is a lower bound, not a schedule" a real check
rather than a warning nobody reads.
"""
from __future__ import annotations

import os

from . import flops_estimate

SMALL_RUN_STEP_THRESHOLD = 2000  # below this, no guardrail is required

# Clock-edge tolerance (s): the profile and config can be touched within the same
# wall-clock second; treat profiles recorded up to this far before config mtime
# as "current" rather than spuriously refusing.
PROFILE_TOLERANCE_S = 60.0

_ASSESSED_FIELDS = ("measured_mfu", "measured_flops_per_sec",
                    "measured_wallclock_per_step", "measured_peak_memory_bytes")


def config_mtime(path: str) -> float:
    return os.path.getmtime(path)


def _profile_is_complete(profile: dict) -> bool:
    return all(profile.get(k) is not None for k in _ASSESSED_FIELDS)


def check_full_run_allowed(
    resource_assumptions: dict,
    requested_steps: int,
    config_path: str,
    small_run_threshold: int = SMALL_RUN_STEP_THRESHOLD,
    expected_fingerprint: dict | None = None,
) -> tuple[bool, str]:
    """Return (allowed, reason). Raises if a full-scale run is refused? No:
    returns a decision; the caller (train.py) enforces it."""
    if requested_steps <= small_run_threshold:
        return True, f"small run ({requested_steps} <= {small_run_threshold} steps): no guardrail"

    profile = resource_assumptions.get("profile", {})
    if not _profile_is_complete(profile):
        return False, (
            "full-scale run refused: resource_assumptions.yaml has no complete "
            "MEASURED profile; run resources/profile_run.py first"
        )
    if profile.get("synthetic"):
        return False, "full-scale run refused: MEASURED profile is from a synthetic run"

    mtime = config_mtime(config_path)
    measured_at = profile.get("measured_at")
    if measured_at is None:
        return False, (
            "full-scale run refused: MEASURED profile has no measured_at timestamp"
        )
    from datetime import datetime
    try:
        measured_epoch = datetime.fromisoformat(measured_at).timestamp()
    except ValueError:
        return False, f"full-scale run refused: unparseable measured_at {measured_at!r}"
    if measured_epoch < mtime - PROFILE_TOLERANCE_S:
        return False, (
            "full-scale run refused: MEASURED profile is older than the current "
            "resource_assumptions.yaml; re-run resources/profile_run.py"
        )

    if expected_fingerprint is not None:
        got = profile.get("fingerprint", {})
        for key, val in expected_fingerprint.items():
            if got.get(key) != val:
                return False, (
                    f"full-scale run refused: profile fingerprint mismatch on "
                    f"{key!r} (expected {val!r}, got {got.get(key)!r})"
                )
    return True, f"MEASURED profile present and current (mfu={profile['measured_mfu']:.4f})"


def estimated_gpu_hours(resource_assumptions: dict, exposures_D: float, T: int) -> float:
    """Planning figure from Table 5; an ESTIMATE, superseded by MEASURED data."""
    mfu = resource_assumptions.get("utilization", {}).get("mfu_estimated", 0.25)
    peak = resource_assumptions.get("hardware", {}).get("peak_flops_bf16", 312e12)
    return flops_estimate.gpu_time_hours(exposures_D, T, peak_flops=peak, mfu=mfu)
