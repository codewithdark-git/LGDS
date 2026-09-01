"""Phase 3 code pilot tests: warning ordering, offline analysis, isolation."""
from __future__ import annotations

import json

from lgds.phase3_code_pilot.y_representation_pilot import (
    EMBEDDED_SAMPLE,
    WARNING,
    build_code_vocab,
    coverage_report,
    main,
    _heuristic_tokenizer,
)


def test_warning_printed_before_report(capsys):
    rc = main(["--vocab-size", "128"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert captured.index("UNRESOLVED") < captured.index("COVERAGE REPORT")


def test_offline_coverage_runs_and_is_sane():
    rtokenizer = build_code_vocab(EMBEDDED_SAMPLE, None, 128)
    report = coverage_report(EMBEDDED_SAMPLE, rtokenizer, None)
    assert report["tokenizer"] == "fallback-heuristic"
    assert 0.0 <= report["mean_oov_rate"] <= 1.0
    assert 0.0 <= report["frac_units_over_10pct_oov"] <= 1.0
    assert "UNRESOLVED" in report["supervision_mismatch"]
    assert report["vocab_size"] == 128


def test_coverage_report_json_serializable():
    rtokenizer = build_code_vocab(EMBEDDED_SAMPLE, None, 128)
    report = coverage_report(EMBEDDED_SAMPLE, rtokenizer, None)
    json.loads(json.dumps(report))
    assert report["samples"] == len(EMBEDDED_SAMPLE)


def test_run_flag_smoke_passes(capsys):
    rc = main(["--run", "--vocab-size", "128"])
    captured = capsys.readouterr().out
    assert rc == 0
    assert "total_loss" in captured
    assert "lang_loss" in captured


def test_heuristic_tokenizer_keeps_structure():
    toks = _heuristic_tokenizer("def f(x):\n    return x + 1\n")
    assert "\n" in toks
    assert any(t.startswith("    ") for t in toks)
    assert any(t in ("+", "=") for t in toks)
