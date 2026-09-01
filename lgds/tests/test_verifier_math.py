"""Math verifier tests (PDF Sec 6.4)."""
from __future__ import annotations

from lgds.data.verifier_math import (
    check_final_answer,
    extract_gsm8k_answer,
    extract_math_answer,
    math_answer_equivalent,
    numeric_equivalent,
    symbolic_equivalent,
)


def test_extract_gsm8k_answer():
    assert extract_gsm8k_answer("... steps ... #### 42") == "42"
    assert extract_gsm8k_answer("#### 1,234") == "1234"
    assert extract_gsm8k_answer("no answer here") is None


def test_extract_math_answer():
    assert extract_math_answer("Therefore \\boxed{17}.") == "17"
    assert extract_math_answer("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert extract_math_answer("none") is None


def test_numeric_equivalence():
    assert numeric_equivalent("42", "42.0")
    assert numeric_equivalent("0.333333333", "1/3") is False  # not numeric
    assert numeric_equivalent("10", "10.000000001", tol=1e-6)


def test_symbolic_equivalence():
    assert symbolic_equivalent("2+2", "4")
    assert symbolic_equivalent("\\frac{1}{2}", "0.5")
    assert symbolic_equivalent("x + x", "2x")
    assert not symbolic_equivalent("x + 1", "x + 2")


def test_math_answer_equivalent():
    assert math_answer_equivalent("42", "42", "gsm8k")
    assert math_answer_equivalent("\\frac{1}{2}", "0.5", "math")
    assert not math_answer_equivalent("42", "43", "math")


def test_check_final_answer_gsm8k():
    trace = "Step 1: add\nStep 2: carry\nFinal answer: 42"
    assert check_final_answer(trace, "42", "gsm8k")


def test_check_final_answer_math():
    trace = "Step 1: factor\nFinal answer: \\boxed{\\frac{1}{2}}"
    assert check_final_answer(trace, "0.5", "math")
