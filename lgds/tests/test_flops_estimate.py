"""FLOPs estimate tests (PDF Sec 8.2, Eq. 15-16)."""
from __future__ import annotations

import pytest

from lgds.resources.flops_estimate import (
    ILLUSTRATIVE_C_EXAMPLE,
    ILLUSTRATIVE_T,
    c_example,
    flops_by_depth,
    gpu_time_hours,
)


def test_illustrative_value_matches_pdf():
    assert c_example(ILLUSTRATIVE_T) == pytest.approx(ILLUSTRATIVE_C_EXAMPLE, rel=1e-3)


def test_t_is_a_parameter():
    depths = flops_by_depth()
    assert sorted(depths) == list(range(1, 9))
    assert depths[6] == pytest.approx(4.873e9, rel=1e-3)
    assert depths[1] < depths[8]


def test_invalid_depth_raises():
    with pytest.raises(ValueError):
        c_example(0)


def test_gpu_time_decreases_with_mfu():
    slow = gpu_time_hours(1e8, 6, mfu=0.03)
    fast = gpu_time_hours(1e8, 6, mfu=0.25)
    assert slow > fast > 0
