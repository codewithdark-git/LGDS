"""Isolated Phase 3 code pilot (rule 3): the unresolved y-representation.

This module is NOT part of the default LGDS pipeline. Nothing under
``lgds/training/`` imports it. It exists to *quantify* why the Eq. 4 objective
does not transfer to code as-is (see README_UNRESOLVED.md):

  * restricted-vocabulary OOV rate of program text under |Sigma| = 8192;
  * structural tokens lost (braces, newline/indent, string quotes, operators);
  * the supervision mismatch: HumanEval grades on execution (pass@1), not on
    token prediction, so ``l_final(y, y_hat)`` has no well-defined code ``y``.

On every invocation it prints the unresolved-y-representation warning BEFORE
any run, then (default) emits a coverage report, and with ``--run`` additionally
exercises the unified loss on code-derived tokens end-to-end.

Usage:
    python3 -m lgds.phase3_code_pilot.y_representation_pilot
    python3 -m lgds.phase3_code_pilot.y_representation_pilot --problems-file p.jsonl
    python3 -m lgds.phase3_code_pilot.y_representation_pilot --run --vocab-size 8192
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter

import torch

from lgds.data.build_restricted_vocab import (
    DEFAULT_VOCAB_SIZE,
    PAD_ID,
    UNK_ID,
    RestrictedTokenizer,
    build_restricted_vocab,
)
from lgds.models.lgds_stack import LGDSStack
from lgds.training.loss import compute_lgds_loss

WARNING = (
    "[phase3] ============================================================\n"
    "[phase3] UNRESOLVED: the LGDS y-representation does not transfer to\n"
    "[phase3] code. Eq. 4 needs per-step r_t in |Sigma|=8192 and a final y;\n"
    "[phase3] code is graded on execution (pass@1), not token prediction.\n"
    "[phase3] This pilot is isolated and never runs in the default pipeline.\n"
    "[phase3] See lgds/phase3_code_pilot/README_UNRESOLVED.md before use.\n"
    "[phase3] ============================================================"
)

# Structural token families that a frequency-restricted vocab typically loses.
STRUCTURAL_PATTERNS = {
    "newline": re.compile(r"\n"),
    "indent": re.compile(r"^[ \t]+$"),
    "open_brace": re.compile(r"^[\[({]$"),
    "close_brace": re.compile(r"^[\])}]$"),
    "string_delim": re.compile(r"^['\"]$|^[\"']{3}$"),
    "operator": re.compile(r"^[+\-*/%=<>!&|^~]+$"),
    "comment": re.compile(r"^#|^//"),
}

# Offline fallback: a handful of public HumanEval-style prompts (illustrative,
# not the full benchmark) so the pilot runs without HF access.
EMBEDDED_SAMPLE = [
    {
        "task_id": "sample-0",
        "prompt": "def sum_list(lst):\n    \"\"\"Return the sum of a list of integers.\"\"\"\n",
        "canonical_solution": "    total = 0\n    for x in lst:\n        total += x\n    return total\n",
    },
    {
        "task_id": "sample-1",
        "prompt": "def has_close_elements(numbers, threshold):\n    \"\"\"Check if any two numbers are closer than threshold.\"\"\"\n",
        "canonical_solution": "    for i in range(len(numbers)):\n        for j in range(i + 1, len(numbers)):\n            if abs(numbers[i] - numbers[j]) < threshold:\n                return True\n    return False\n",
    },
    {
        "task_id": "sample-2",
        "prompt": "def string_xor(a, b):\n    \"\"\"Return the XOR of two binary strings.\"\"\"\n",
        "canonical_solution": "    return ''.join('0' if x == y else '1' for x, y in zip(a, b))\n",
    },
]


def _heuristic_tokenizer(text: str) -> list[str]:
    """Fallback subword-ish tokenizer when Qwen3's is unavailable.

    Splits code on whitespace while keeping newlines, indentation runs, string
    delimiters, and operator runs as their own tokens, so the coverage report
    is meaningful even offline.
    """
    tokens = re.findall(
        r"\n|^[ \t]+|[ \t]+$|(?:^|(?<=[ \t]))(?:['\"]{3}|['\"])(?:[^'\"]*?)(?:['\"]{3}|['\"])"
        r"|[A-Za-z_]\w*|\d+[A-Za-z_]\w*|\d+\.\d+|\d+|==|!=|<=|>=|\+=|-=|\*\*|//|->|[+\-*/%=<>!&|^~]"
        r"|[\[\]{}(),.;:]",
        text,
        flags=re.MULTILINE,
    )
    return tokens


def load_humaneval(problems_file: str | None) -> list[dict]:
    """Load HumanEval problems from a JSONL file, HF, or the embedded sample.

    JSONL entries: {"task_id", "prompt", "canonical_solution", "test"}.
    """
    if problems_file:
        with open(problems_file) as f:
            return [json.loads(line) for line in f if line.strip()]
    try:
        from datasets import load_dataset

        ds = load_dataset("openai/human_eval", split="test")
        return [
            {
                "task_id": ex["task_id"],
                "prompt": ex["prompt"],
                "canonical_solution": ex["canonical_solution"],
                "test": ex["test"],
            }
            for ex in ds
        ]
    except Exception:
        return list(EMBEDDED_SAMPLE)


def load_base_tokenizer():
    """Prefer Qwen3's tokenizer (real subwords); fall back to the heuristic."""
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
        return tok
    except Exception:
        return None


def _tokenize(base, text: str) -> list[str]:
    if base is not None:
        return base.tokenize(text)
    return _heuristic_tokenizer(text)


def build_code_vocab(problems: list[dict], base, vocab_size: int) -> RestrictedTokenizer:
    tokens: list[str] = []
    for p in problems:
        tokens.extend(_tokenize(base, p["prompt"]))
        tokens.extend(_tokenize(base, p["canonical_solution"]))
    return build_restricted_vocab(tokens, vocab_size=vocab_size)


def coverage_report(
    problems: list[dict],
    rtokenizer: RestrictedTokenizer,
    base,
) -> dict:
    """OOV rate, structural losses, and the supervision mismatch statement."""
    oov_rates: list[float] = []
    structural_lost = Counter()
    total_struct = Counter()
    for p in problems:
        for text in (p["prompt"], p["canonical_solution"]):
            toks = _tokenize(base, text)
            ids = rtokenizer.encode_tokens(toks)
            oov = sum(1 for t, i in zip(toks, ids) if i == UNK_ID)
            oov_rates.append(oov / max(len(toks), 1))
            for i, tok in enumerate(toks):
                if ids[i] == UNK_ID:
                    for family, pat in STRUCTURAL_PATTERNS.items():
                        if pat.search(tok):
                            structural_lost[family] += 1
                for family, pat in STRUCTURAL_PATTERNS.items():
                    if pat.search(tok):
                        total_struct[family] += 1
    n = len(oov_rates) or 1
    oov_mean = sum(oov_rates) / n
    oov_over_10pct = sum(1 for r in oov_rates if r > 0.10) / n
    report = {
        "tokenizer": "qwen3" if base is not None else "fallback-heuristic",
        "vocab_size": rtokenizer.vocab_size,
        "n_sigma_used": rtokenizer.n_sigma,
        "samples": len(problems),
        "mean_oov_rate": round(oov_mean, 4),
        "frac_units_over_10pct_oov": round(oov_over_10pct, 4),
        "structural_tokens_lost_frac": {
            k: round(v / max(total_struct[k], 1), 4)
            for k, v in structural_lost.items()
        },
        "supervision_mismatch": (
            "HumanEval grades on execution (pass@1 on hidden unit tests); "
            "l_final(y, y_hat) in Eq. 4 has no well-defined code y, and r_t "
            "has no code-native step decomposition. UNRESOLVED."
        ),
    }
    return report


def _smoke_run(rtokenizer: RestrictedTokenizer, base) -> dict:
    """Exercise the unified loss on code-derived tokens (after the warning)."""
    torch.manual_seed(0)
    l_max = 8
    stack = LGDSStack(
        d_model=32, d_z=16, hidden_expansion=32, l_max=l_max,
        vocab_size=rtokenizer.vocab_size,
    )
    B, T = 2, 3
    x = torch.randn(B, 32)
    z_traj, step_logits = stack(x, t_max=T)
    z_traj = torch.stack(z_traj, 1)
    step_logits = torch.stack(step_logits, 1)
    sample_tokens = [
        _tokenize(base, "def f(x):\n    return x + 1\n"),
        _tokenize(base, "return sum(lst) / len(lst)\n"),
    ]
    r_targets = torch.zeros(B, T, l_max, dtype=torch.long)
    final_target = torch.zeros(B, l_max, dtype=torch.long)
    for b, toks in enumerate(sample_tokens):
        ids = rtokenizer.encode_tokens(toks)[:l_max]
        ids = ids + [PAD_ID] * (l_max - len(ids))
        r_targets[b] = torch.tensor(ids)
        final_target[b] = torch.tensor(ids)
    entropies = torch.rand(B, T)
    loss_cfg = {"mu_scheme": "entropy", "mu_lang": 0.5, "r_source": "teacher",
                "gamma": 1.0}
    out = compute_lgds_loss(z_traj, step_logits, final_target, r_targets,
                            entropies, loss_cfg, T=T)
    return {
        "batch": B,
        "T": T,
        "total_loss": float(out["total"].mean().item()),
        "final_loss": float(out["final_loss"].mean().item()),
        "lang_loss": float(out["lang_loss"].mean().item()),
        "params": sum(p.numel() for p in stack.parameters()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LGDS Phase 3 code pilot (isolated)")
    ap.add_argument("--problems-file", default=None,
                    help="JSONL of {task_id, prompt, canonical_solution, test}")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    ap.add_argument("--run", action="store_true",
                    help="also exercise the unified loss after the warning")
    args = ap.parse_args(argv)

    print(WARNING, flush=True)

    problems = load_humaneval(args.problems_file)
    base = load_base_tokenizer()
    rtokenizer = build_code_vocab(problems, base, args.vocab_size)
    report = coverage_report(problems, rtokenizer, base)

    print("[phase3] COVERAGE REPORT", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    if args.run:
        print("[phase3] Running smoke pass through the unified loss (isolated)...",
              flush=True)
        smoke = _smoke_run(rtokenizer, base)
        print(json.dumps(smoke, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
