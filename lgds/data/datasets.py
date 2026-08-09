"""Dataset loaders and record encoding (GSM8K, MATH; ARC and HumanEval later).

Loads raw benchmark examples as {"id", "problem", "answer"} records and encodes
retained teacher traces into restricted-vocabulary tensors for training.

Dataset access notes (flagged, not silently worked around):
  * GSM8K (`openai/gsm8k`) is open.
  * MATH (`competition_math`) is gated on HuggingFace auth; use ``huggingface-cli
    login``. If unavailable, ``HuggingFaceH4/MATH-500`` provides an eval split.
  * ARC-AGI-1/2 and HumanEval are Phase 2/3 and handled separately.
"""
from __future__ import annotations

import json
import os

from .build_restricted_vocab import RestrictedTokenizer


def load_gsm8k(split: str = "train") -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    records = []
    for i, ex in enumerate(ds):
        records.append({
            "id": f"gsm8k-{split}-{i}",
            "problem": ex["question"],
            "answer": ex["answer"].strip(),
            "domain": "gsm8k",
        })
    return records


def load_math(split: str = "train") -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("competition_math", split=split)
    records = []
    for i, ex in enumerate(ds):
        records.append({
            "id": f"math-{split}-{i}",
            "problem": ex["problem"],
            "answer": ex["solution"].strip(),
            "domain": "math",
        })
    return records


def load_math500() -> list[dict]:
    """HuggingFaceH4/MATH-500: a 500-problem eval split of MATH (no gating)."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    records = []
    for i, ex in enumerate(ds):
        records.append({
            "id": f"math500-{i}",
            "problem": ex["problem"],
            "answer": ex["solution"].strip(),
            "domain": "math",
        })
    return records


def encode_records(
    records: list[dict],
    rtokenizer: RestrictedTokenizer,
    base_tokenizer,
    l_max: int = 16,
) -> list[dict]:
    """Fill in restricted-vocab ``tokens`` for every step and the final answer.

    Steps already carrying ``token_strings`` are re-encoded deterministically via
    the restricted tokenizer (OOV tokens -> id 0, so the OOV mapping is
    deterministic per token and C' multiset preservation is unaffected).
    """
    for rec in records:
        steps = []
        for step in rec["steps"]:
            toks = step.get("token_strings")
            if toks is None:
                toks = base_tokenizer.tokenize(step["text"])
            ids = rtokenizer.encode_tokens(toks)
            ids = ids[:l_max]
            if len(ids) < l_max:
                ids = ids + [0] * (l_max - len(ids))
            steps.append({**step, "tokens": ids})
        rec["steps"] = steps
        rec["final_target"] = rtokenizer.encode(rec["final_answer"], base_tokenizer, l_max)
    return records


def build_corpus_tokens(records: list[dict]) -> list[str]:
    """All token strings across retained step targets, used to build the
    restricted vocabulary (PDF Sec 7.3: vocabulary from the corpus of
    teacher-generated intermediate reasoning traces)."""
    tokens: list[str] = []
    for rec in records:
        for step in rec.get("steps", []):
            tokens.extend(step.get("token_strings", []))
    return tokens


def save_records(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def load_records(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
