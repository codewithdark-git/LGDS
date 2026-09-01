"""Teacher trace-generation tests (PDF Sec 6.4, prompt Sec 4).

Uses mock model/tokenizer so the pipeline logic is tested without a real LLM or
network access.
"""
from __future__ import annotations

import random

import pytest

from lgds.data.teacher_generate import (
    TeacherConfig,
    build_prompt,
    build_records,
    compute_step_entropies,
    generate_traces,
    parse_trace,
    retain_by_verifier,
)


class MockTokenizer:
    """Deterministic whitespace tokenizer with lossless id<->token mapping."""

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._tok2id = {}
        self._id2tok = {0: "", 1: ""}
        self._next = 2

    def tokenize(self, text):
        return text.split()

    def _id(self, tok):
        if tok not in self._tok2id:
            self._tok2id[tok] = self._next
            self._id2tok[self._next] = tok
            self._next += 1
        return self._tok2id[tok]

    def encode_text(self, text):
        # Newline-preserving encoding so parse_trace sees real line boundaries.
        ids = [1]
        for line in text.split("\n"):
            for w in line.split():
                ids.append(self._id(w))
            ids.append(self._id("\n"))
        return ids[:-1]

    def __call__(self, texts, return_tensors=None, padding=None, truncation=None):
        import torch
        rows = [self.encode_text(t) for t in texts]
        width = max(len(r) for r in rows)
        ids = [r + [0] * (width - len(r)) for r in rows]
        mask = [[1] * len(r) + [0] * (width - len(r)) for r in rows]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
        return {"input_ids": ids, "attention_mask": mask}

    def batch_decode(self, sequences, skip_special_tokens=True):
        if hasattr(sequences, "numpy"):
            sequences = sequences.tolist()
        parts = []
        for seq in sequences:
            rendered = [self._id2tok.get(i, "") for i in seq if i not in (0, 1)]
            parts.append("".join("\n" if t == "\n" else (" " + t) for t in rendered).lstrip())
        return parts


class MockModel:
    """Returns one canned trace per requested sequence via the tokenizer."""

    def __init__(self, tokenizer, traces):
        self._tok = tokenizer
        self._traces = traces
        self._calls = 0

    def generate(self, input_ids=None, **kwargs):
        import torch
        n = kwargs.get("num_return_sequences", 1)
        batch = input_ids.shape[0]
        out = []
        for b in range(batch):
            for _ in range(n):
                trace = self._traces[(self._calls + b) % len(self._traces)]
                self._calls += 1
                out.append(self._tok.encode_text(trace))
        width = max(len(row) for row in out)
        padded = [row + [self._tok.eos_token_id] * (width - len(row)) for row in out]
        return torch.tensor(padded)


TRACE_OK = (
    "Step 1: parse the problem\n"
    "Step 2: carry the one\n"
    "Step 3: combine terms\n"
    "Final answer: 42"
)
TRACE_BAD = "Step 1: guess\nFinal answer: 43"
TRACE_NO_ANSWER = "Step 1: think\nStep 2: think again"


def test_build_prompt_contains_problem():
    p = build_prompt("2+2", "math")
    assert "2+2" in p and "Step k:" in p


def test_parse_trace_ok():
    toks = MockTokenizer()
    ro = parse_trace(TRACE_OK, t_max=8, l_max=16, tokenizer=toks)
    assert ro is not None
    assert ro.final_answer == "42"
    assert len(ro.steps) == 3
    assert ro.token_strings[0] == ["parse", "the", "problem"]


def test_parse_trace_truncates_steps_and_caps_t():
    toks = MockTokenizer()
    ro = parse_trace(TRACE_OK, t_max=2, l_max=2, tokenizer=toks)
    assert ro is not None
    assert len(ro.steps) == 2
    assert len(ro.token_strings[0]) == 2


def test_parse_trace_missing_answer_returns_none():
    assert parse_trace(TRACE_NO_ANSWER, 8, 16, MockTokenizer()) is None


def test_compute_step_entropies_pools_across_rollouts():
    toks = MockTokenizer()
    r1 = parse_trace(TRACE_OK, 8, 16, toks)
    r2 = parse_trace(TRACE_OK, 8, 16, toks)
    ents = compute_step_entropies([r1, r2], t_max=3)
    assert len(ents) == 3
    assert all(e > 0 for e in ents)


def test_retain_by_verifier_filters():
    toks = MockTokenizer()
    ro_ok = parse_trace(TRACE_OK, 8, 16, toks)
    ro_bad = parse_trace(TRACE_BAD, 8, 16, toks)
    kept = retain_by_verifier([ro_ok, ro_bad], "42", "math")
    assert len(kept) == 1 and kept[0] is ro_ok


def test_generate_traces_mock_model():
    tok = MockTokenizer()
    model = MockModel(tok, [TRACE_OK])
    examples = [{"id": "e0", "problem": "1+1", "answer": "42"}]
    cfg = TeacherConfig(n_rollouts=4, t_max=8, l_max=16)
    grouped = generate_traces(model, tok, examples, cfg, domain="math")
    assert len(grouped["e0"]) == 4


def test_build_records_retains_verified_only():
    toks = MockTokenizer()
    model = MockModel(toks, [TRACE_OK, TRACE_BAD])  # half the rollouts are wrong
    examples = [{"id": "e0", "problem": "1+1", "answer": "42"}]
    cfg = TeacherConfig(n_rollouts=8, t_max=8, l_max=16, seed=0)
    rollouts = generate_traces(model, toks, examples, cfg, domain="math")
    records = build_records(examples, rollouts, cfg, domain="math")
    assert len(records) == 1
    rec = records[0]
    assert rec["final_answer"] == "42"
    assert len(rec["steps"]) == 3
    assert len(rec["entropies"]) == 3
    assert rec["n_rollouts_retained"] >= 1
