"""Restricted vocabulary tests (PDF Sec 5.2 / Sec 7.3)."""
from __future__ import annotations

import pytest

from lgds.data.build_restricted_vocab import (
    PAD_ID,
    UNK_ID,
    RestrictedTokenizer,
    build_restricted_vocab,
    load_or_build_vocab,
)

CORPUS = [
    "step", "step", "the", "the", "the", "answer", "is", "is", "is", "is",
    "42", "42", "add", "add", "add", "multiply", "multiply", "divide", "subtract",
]


class _WS:
    """Whitespace tokenizer stand-in for tests."""

    def tokenize(self, text):
        return text.split()


@pytest.fixture(scope="module")
def tok() -> RestrictedTokenizer:
    return build_restricted_vocab(CORPUS, vocab_size=8)


def test_vocab_size_exact(tok):
    assert tok.vocab_size == 8
    # ids 0 (PAD) and 1 (UNK) are reserved; the rest are the most frequent tokens.
    assert tok.n_sigma == tok.vocab_size - 2


def test_oov_encoded_to_unk(tok):
    assert tok.encode_tokens(["not-in-vocab"]) == [UNK_ID]


def test_encode_truncates_and_pads(tok):
    base = _WS()
    ids = tok.encode("is is is is is is is is is is is is is is is is is is is is", base, l_max=16)
    assert len(ids) == 16
    ids2 = tok.encode("is", base, l_max=16)
    assert len(ids2) == 16
    assert ids2[0] != PAD_ID
    assert all(i == PAD_ID for i in ids2[1:])


def test_roundtrip_save_load(tmp_path):
    tok = build_restricted_vocab(CORPUS, vocab_size=8)
    path = str(tmp_path / "vocab.json")
    tok.save(path)
    loaded = RestrictedTokenizer.load(path)
    assert loaded.token_to_id == tok.token_to_id
    assert loaded.vocab_size == 8


def test_load_or_build(tmp_path):
    path = str(tmp_path / "vocab.json")
    built = load_or_build_vocab(path, CORPUS, vocab_size=8)
    again = load_or_build_vocab(path, None, vocab_size=8)
    assert again.token_to_id == built.token_to_id
