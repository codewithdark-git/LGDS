"""Condition C' control generation (PDF Sec 6.2 Table 4, prompt Sec 3).

C' replaces r_t with a token-shuffled permutation of itself. The shuffle is an
exact permutation of the restricted-vocab token sequence, so it preserves:
  * token length, and
  * token-frequency distribution (the multiset is unchanged),
which guarantees H(r_t) -- the entropy driving lambda_t (Eq. 11) -- is computed
identically to Condition A. Only semantic/syntactic structure differs.

C' targets MUST be generated from the same retained r_t corpus used for A
(prompt Sec 4 step 5), not from independent data.
"""
from __future__ import annotations

import random


def sample_permutation(length: int, rng: random.Random, max_tries: int = 100) -> list[int]:
    """Return a permutation of range(length) that differs from the identity."""
    if length < 2:
        return list(range(length))
    for _ in range(max_tries):
        perm = list(range(length))
        rng.shuffle(perm)
        if perm != list(range(length)):
            return perm
    raise RuntimeError("shuffle produced identity permutation repeatedly")


def apply_permutation(seq: list, perm: list[int]) -> list:
    if len(seq) != len(perm):
        raise ValueError(f"seq ({len(seq)}) and permutation ({len(perm)}) length mismatch")
    return [seq[i] for i in perm]


def shuffle_step(step: dict, rng: random.Random) -> dict:
    """Return a token-shuffled copy of a step record.

    Both the restricted-vocab id list and the human-readable token strings are
    permuted with the same permutation, so length and token-frequency
    distribution are preserved exactly and the rendered text stays consistent.
    """
    ids = list(step["tokens"])
    perm = sample_permutation(len(ids), rng)
    shuffled = {"tokens": apply_permutation(ids, perm)}
    if "token_strings" in step:
        shuffled["token_strings"] = apply_permutation(list(step["token_strings"]), perm)
    if "text" in step:
        shuffled["text"] = "".join(
            t if t is not None else "<unk>" for t in shuffled.get("token_strings", [])
        )
    return shuffled


def generate_cprime_targets(records: list[dict], seed: int = 0) -> list[dict]:
    """Add a ``shuffled_steps`` field to each record (Condition C' targets).

    Each record's steps must already carry ``tokens`` (restricted-vocab id list)
    and optionally ``token_strings`` for rendering.
    """
    rng = random.Random(seed)
    for rec in records:
        rec["shuffled_steps"] = [shuffle_step(step, rng) for step in rec.get("steps", [])]
    return records
