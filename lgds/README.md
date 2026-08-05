# LGDS — Step-Synchronized Language Supervision

Recursive latent reasoning stack (init projection `phi_theta` + `W_proj`,
recursive block `f_theta`, step-indexed decode head `g_theta`) trained on top of
a **frozen** Qwen3-1.7B backbone, per the LGDS research proposal (`lgds.pdf`)
and implementation spec (`claude-code-prompt.md`). The PDF is authoritative.

Trainable stack: **40,926,208** parameters exactly (at `d_model=2048`).

## Status (honest)

| Phase | Status |
|---|---|
| Phase 0 — scaffold, architecture, exact params, configs | DONE (tested) |
| Phase 1a — math data pipeline (GSM8K/MATH, teacher gen, verifiers, vocab, audit, C') | DONE (tested) |
| Phase 1b — unified loss + Conditions A/A'/B/C/C'/D/E, trainer, guardrail | DONE (tested) |
| Phase 1c — diagnostics (Lipschitz, fixed-point clustering, go/no-go) | DONE (tested) |
| Phase 1d — real runs on GSM8K+MATH (3 seeds, T sweep) | NOT RUN — no GPU here; needs `profile_run` then `train.py` |
| Phase 2 — Conditions B/D/E, ARC-AGI-1/2, GRPO | GATED on go/no-go PASS; not run |
| Phase 3 — HumanEval code pilot | ISOLATED; y-representation UNRESOLVED (see `lgds/phase3_code_pilot/README_UNRESOLVED.md`) |

**Not implemented / not verified:**
- No real model training has run (this environment is CPU-only). The exact
  trainable-parameter count and a 30-step Condition-A smoke run were verified.
- Real MATH requires HF auth (`competition_math`); ARC-AGI-2 needs its own
  access; HumanEval is gated behind the unresolved representation question.
- `gamma` (Eq. 11) is an intentional sweep parameter; no value is baked in.
- `partial_finetune` and GRPO remain Phase-2 exploratory options.

## Quick start

```bash
python3 -m pytest lgds/tests -q          # 70 tests
python3 -m lgds.resources.param_count    # exact 40,926,208 assert
python3 -m lgds.resources.profile_run --synthetic   # MEASURED profile (CPU only)
python3 -m lgds.phase3_code_pilot.y_representation_pilot --run   # Phase 3 pilot
```

## Structure

- `lgds/models/` — backbone (frozen), `init_projection`, `recursive_block`,
  `decode_head`, `hrm_block` (B), `lgds_stack`.
- `lgds/configs/` — `architecture.yaml`, `conditions/{A..E}.yaml`,
  `resource_assumptions.yaml` (every field tagged ASSUMED/MEASURED).
- `lgds/data/` — loaders, teacher generation (8 rollouts), verifiers, restricted
  vocabulary (|Sigma|=8192), audit sampling, C' shuffle control.
- `lgds/training/` — the **single** parameterized loss (Eq. 4), `mu_t` schedules,
  collation, and `train.py` (one entrypoint; Phase-2 gate + resource guardrail).
- `lgds/diagnostics/` — Lipschitz estimate, fixed-point clustering, go/no-go.
- `lgds/resources/` — exact param counts, FLOPs, `profile_run`, guardrail.
- `lgds/phase3_code_pilot/` — isolated code pilot (never in the default pipeline).
- `lgds/tests/` — 70 passing tests.
- `PLAN.md`, `lgds/TRACEABILITY.md` — plan and spec->code map.

## Guardrails (prompt Sec 6)

`train.py` refuses full-scale launches (>2000 steps) unless
`resource_assumptions.yaml` carries a current, non-synthetic MEASURED profile
matching the runtime backbone fingerprint. Phase-2 conditions (B/D/E) refuse
without a go/no-go PASS (`--override-go` forces, logged).
