"""C' shuffle-control tests (prompt rule 2; PDF Sec 6.2 Table 4).

The shuffle MUST preserve token length and token-frequency distribution exactly,
so that H(r_t) and hence lambda_t (Eq. 11) are identical to Condition A.
"""
from __future__ import annotations

from collections import Counter
from math import log

from lgds.data.shuffle_control import generate_cprime_targets, shuffle_step
from lgds.data.teacher_generate import compute_step_entropies


def _sample_step(tokens, strings):
    return {"tokens": list(tokens), "token_strings": list(strings),
            "text": "".join(strings)}


def _entropy(token_ids):
    counts = Counter(token_ids)
    total = sum(counts.values())
    return -sum((c / total) * log(c / total) for c in counts.values())


def test_shuffled_step_preserves_length_and_frequency():
    tokens = [1, 5, 5, 7, 0, 9, 5, 2, 2, 2, 3, 3]
    strings = ["a", "b", "b", "c", "z", "d", "b", "e", "e", "e", "f", "f"]
    step = _sample_step(tokens, strings)
    shuffled = shuffle_step(step, __import__("random").Random(42))
    assert shuffled["tokens"] != step["tokens"]          # not the identity permutation
    assert len(shuffled["tokens"]) == len(step["tokens"])
    assert Counter(shuffled["tokens"]) == Counter(step["tokens"])
    assert Counter(shuffled["token_strings"]) == Counter(step["token_strings"])
    assert len(shuffled["text"]) == len(step["text"])


def test_entropy_identical_under_shuffle():
    """H(r_t) depends only on token frequencies -> lambda_t identical for C'."""
    tokens = [1, 5, 5, 7, 0, 9, 5, 2, 2, 2, 3, 3]
    step = _sample_step(tokens, [f"t{i}" for i in tokens])
    shuffled = shuffle_step(step, __import__("random").Random(0))
    assert _entropy(step["tokens"]) == _entropy(shuffled["tokens"])


def test_generate_cprime_targets_from_same_corpus():
    records = [
        {"id": "0", "steps": [
            {"tokens": [1, 2, 2, 3], "token_strings": ["a", "b", "b", "c"], "text": "abbc"},
            {"tokens": [4, 1, 1, 1], "token_strings": ["d", "a", "a", "a"], "text": "daaa"},
        ]},
        {"id": "1", "steps": [
            {"tokens": [9, 9], "token_strings": ["x", "x"], "text": "xx"},
        ]},
    ]
    out = generate_cprime_targets(records, seed=123)
    for rec, rec_out in zip(records, out):
        assert len(rec_out["shuffled_steps"]) == len(rec["steps"])
        for orig, shuf in zip(rec["steps"], rec_out["shuffled_steps"]):
            assert Counter(shuf["tokens"]) == Counter(orig["tokens"])
            assert len(shuf["tokens"]) == len(orig["tokens"])


def test_generate_cprime_targets_deterministic_per_seed():
    records = [
        {"id": "0", "steps": [
            {"tokens": [1, 2, 2, 3, 4, 5, 6], "token_strings": list("abcdefg"), "text": "abcdefg"},
        ]},
    ]
    a = generate_cprime_targets([dict(records[0])], seed=7)
    b = generate_cprime_targets([dict(records[0])], seed=7)
    assert a[0]["shuffled_steps"][0]["tokens"] == b[0]["shuffled_steps"][0]["tokens"]
