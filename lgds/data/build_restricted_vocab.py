"""Restricted vocabulary |Sigma| = 8192 (PDF Sec 5.2, Sec 7.3).

The restricted output vocabulary used by g_theta is built by selecting the most
frequent subword tokens under Qwen3's own tokenizer across the teacher-generated
corpus. Implementation decision: id 0 is reserved as PAD and id 1 as UNK/OOV, and
the remaining (vocab_size - 2) slots are the most frequent corpus tokens, so
|Sigma| = 8192 exactly and W_v keeps the size computed in Sec 5.2. The OOV
mapping is deterministic per token, so the C' token-frequency-preservation
property is unaffected.
"""
from __future__ import annotations

import json
import os
from collections import Counter

PAD_ID = 0
UNK_ID = 1
DEFAULT_VOCAB_SIZE = 8192


class RestrictedTokenizer:
    """Encodes teacher text into the restricted |Sigma| vocabulary.

    ``token_to_id`` maps token strings to ids in [0, vocab_size); ``id_to_token``
    is the inverse. id 0 is PAD; id 1 is UNK/OOV.
    """

    def __init__(self, token_to_id: dict[str, int], vocab_size: int = DEFAULT_VOCAB_SIZE):
        if len(token_to_id) > vocab_size:
            raise ValueError(
                f"token_to_id has {len(token_to_id)} entries, exceeds vocab_size {vocab_size}"
            )
        self.vocab_size = vocab_size
        self.token_to_id = dict(token_to_id)
        self.id_to_token = {v: k for k, v in token_to_id.items()}

    @property
    def n_sigma(self) -> int:
        return len(self.token_to_id)

    def encode_tokens(self, token_strings: list[str]) -> list[int]:
        return [self.token_to_id.get(tok, UNK_ID) for tok in token_strings]

    def encode(self, text: str, base_tokenizer, l_max: int) -> list[int]:
        """Tokenize text with the base tokenizer, map to Sigma ids, truncate and
        pad with PAD id to exactly l_max."""
        ids = self.encode_tokens(base_tokenizer.tokenize(text))
        ids = ids[:l_max]
        if len(ids) < l_max:
            ids = ids + [PAD_ID] * (l_max - len(ids))
        return ids

    def save(self, path: str) -> None:
        payload = {"vocab_size": self.vocab_size, "token_to_id": self.token_to_id}
        with open(path, "w") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "RestrictedTokenizer":
        with open(path) as f:
            payload = json.load(f)
        return cls(payload["token_to_id"], vocab_size=payload["vocab_size"])


def build_restricted_vocab(
    token_strings: list[str],
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> RestrictedTokenizer:
    """Build the restricted vocabulary from a corpus of token strings.

    Keeps the (vocab_size - 2) most frequent tokens plus reserved ids 0 (PAD)
    and 1 (UNK).
    """
    if vocab_size < 3:
        raise ValueError(f"vocab_size must be >= 3, got {vocab_size}")
    counts = Counter(token_strings)
    top = [tok for tok, _ in counts.most_common(vocab_size - 2) if tok]
    token_to_id = {tok: i + 2 for i, tok in enumerate(top)}
    return RestrictedTokenizer(token_to_id, vocab_size=vocab_size)


def collect_tokens_from_records(records: list[dict], tokenize) -> list[str]:
    """Flatten every step target (and final answer) token into one list.

    ``tokenize`` is the base tokenizer's tokenize(text) -> list[str]. Only tokens
    of *retained* traces feed the vocabulary (prompt Sec 4 step 4).
    """
    tokens: list[str] = []
    for rec in records:
        for step in rec.get("steps", []):
            tokens.extend(tokenize(step["text"]))
        tokens.extend(tokenize(rec.get("final_answer", "")))
    return tokens


def load_or_build_vocab(
    vocab_path: str,
    token_strings: list[str] | None,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
) -> RestrictedTokenizer:
    """Load a previously saved vocabulary or build and save it."""
    if os.path.exists(vocab_path):
        return RestrictedTokenizer.load(vocab_path)
    if token_strings is None:
        raise FileNotFoundError(f"vocab file not found at {vocab_path} and no corpus provided")
    tok = build_restricted_vocab(token_strings, vocab_size=vocab_size)
    tok.save(vocab_path)
    return tok
