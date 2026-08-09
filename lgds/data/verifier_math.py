"""Math domain verifiers (PDF Sec 6.4 / prompt Sec 4).

Verifier agreement filtering: retain only traces whose final answer agrees with a
domain-specific verifier. For math: symbolic or numerical equivalence checking
(GSM8K: numerical equivalence; MATH: symbolic/numerical equivalence after LaTeX
normalization).
"""
from __future__ import annotations

import re

import sympy as sp

# --- answer extraction ------------------------------------------------------

# GSM8K canonical answers end with "#### <number>"; teacher traces end with
# "Final answer: <number>". Both are accepted. Also handle $ signs and \boxed{}.
_GSM8K_ANSWER_RE = re.compile(r"(?:####|Final\s+answer\s*:)\s*(-?[\d,]+(?:\.[\d,]+)?)")
_BOXED_START = re.compile(r"\\boxed\{")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER_RE = re.compile(r"Final\s+answer\s*:?\s*([^\n]+)$", re.IGNORECASE | re.MULTILINE)


def extract_gsm8k_answer(text: str) -> str | None:
    """Parse the final number from a GSM8K-style solution."""
    # Try "Final answer: X" or "Final answer X" format
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).replace(",", "").replace("$", "").strip()
    # Try \boxed{...} format
    m = _BOXED_RE.search(text)
    if m:
        return m.group(1).replace(",", "").replace("$", "").strip()
    # Try #### X format (original GSM8K)
    m = re.search(r"####\s*(-?[\d,]+\.?[\d,]*)", text)
    if m:
        return m.group(1).replace(",", "")
    return None


def extract_math_answer(text: str) -> str | None:
    """Parse the content of the OUTERMOST \\boxed{...}, handling nested braces.

    A simple brace counter walks from the first ``\\boxed{`` so answers like
    ``\\boxed{\\frac{1}{2}}`` yield ``\\frac{1}{2}`` rather than ``1``.
    """
    start = _BOXED_START.search(text)
    if start is None:
        return None
    i = start.end() - 1  # position of the opening '{'
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None


# --- equivalence ------------------------------------------------------------

def _to_number(s: str) -> float | None:
    s = s.strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def numeric_equivalent(a: str, b: str, tol: float = 1e-9) -> bool:
    """Numerical equivalence with tolerance."""
    na, nb = _to_number(a), _to_number(b)
    if na is None or nb is None:
        return False
    return abs(na - nb) <= tol * max(1.0, abs(na), abs(nb))


def _normalize_latex(s: str) -> str:
    s = re.sub(r"\\(?:operatorname|mathrm|text)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\times|\\cdot", "*", s)
    s = re.sub(r"\\,|\s+", "", s)
    return s


_SYMPY_TRANSFORMS = None


def _sympy_expr(s: str):
    global _SYMPY_TRANSFORMS
    if _SYMPY_TRANSFORMS is None:
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )
        _SYMPY_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
    # parse_expr (not sympify) so implicit multiplication like "2x" parses.
    return sp.parsing.sympy_parser.parse_expr(
        _normalize_latex(s), transformations=_SYMPY_TRANSFORMS
    )


def symbolic_equivalent(a: str, b: str) -> bool:
    """Symbolic equivalence via sympy simplification."""
    if numeric_equivalent(a, b):
        return True
    try:
        return sp.simplify(_sympy_expr(a) - _sympy_expr(b)) == 0
    except Exception:
        return False


def math_answer_equivalent(a: str, b: str, domain: str = "math") -> bool:
    """Domain-appropriate equivalence for final answers."""
    if numeric_equivalent(a, b):
        return True
    if domain == "gsm8k":
        return False
    return symbolic_equivalent(a, b)


def check_final_answer(model_output: str, reference_answer: str, domain: str) -> bool:
    """Verifier used to filter teacher traces: does a produced trace agree with
    the ground-truth final answer? Mirrors how evaluation exact-match works."""
    if domain == "gsm8k":
        got = extract_gsm8k_answer(model_output)
        result = got is not None and math_answer_equivalent(got, reference_answer, "gsm8k")
        if not result:
            print(f"[DEBUG verifier] GSM8K FAIL: got='{got}', ref='{reference_answer}', output='{model_output[:200]}'")
        return result
    if domain == "math":
        got = extract_math_answer(model_output)
        result = got is not None and math_answer_equivalent(got, reference_answer, "math")
        if not result:
            print(f"[DEBUG verifier] MATH FAIL: got='{got}', ref='{reference_answer}', output='{model_output[:200]}'")
        return result
    raise ValueError(f"unknown domain {domain!r}")
