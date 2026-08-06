# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**LGDS** (Step-Synchronized Language Supervision for Recursive Latent Reasoning) implements a recursive latent reasoning stack trained on top of a **frozen Qwen3-1.7B backbone**. The trainable stack (40,926,208 parameters at `d_model=2048`) consists of:

- **Init projection** (`phi_theta` + `W_proj`): projects pooled backbone output to latent space `d_z=1024`
- **Recursive block** (`f_theta`): 2-layer MLP with hidden expansion 4096, applies `T` recursion steps with detached gradients (PDF Def 3.1)
- **Decode head** (`g_theta`): fixed-length non-autoregressive decoder, `L_max=16`, restricted vocabulary `|Σ|=8192`

## Commands

### Testing
```bash
# Run all 70 tests
python -m pytest lgds/tests -q

# Run specific test file
python -m pytest lgds/tests/test_param_counts.py -v
python -m pytest lgds/tests/test_configs.py -v
python -m pytest lgds/tests/test_loss_conditions_share_path.py -v
```

### Parameter counting (exact assertions)
```bash
# Exact count: 40,926,208 at d_model=2048
python -m lgds.resources.param_count
```

### Profiling (required before full-scale training)
```bash
# Synthetic profile (CPU only, no real backbone)
python -m lgds.resources.profile_run --synthetic

# Real profile (requires GPU + HF access for Qwen3-1.7B)
python -m lgds.resources.profile_run
```

### Training (single entrypoint, condition via config)
```bash
# Smoke run (synthetic data, 30 steps, Condition A)
python -m lgds.training.train --condition A --data data/processed/gsm8k_train.jsonl --t-depth 6 --steps 30 --device cpu

# Full run (requires MEASURED profile in resource_assumptions.yaml, go/no-go PASS for Phase 2)
python -m lgds.training.train --condition A --data data/processed/gsm8k_train.jsonl --t-depth 6 --steps 100000 --gamma 0.5

# Phase 2 conditions require go/no-go or explicit override (logged)
python -m lgds.training.train --condition B --data data/processed/gsm8k_train.jsonl --t-depth 6 --steps 50000 --override-go
```

### Go/No-Go Evaluation
```bash
# Consumes results JSON with 3-seed accuracies for A, A', C'
python -m lgds.diagnostics.go_no_go --results results.json --out go_no_go_report.json
```

### Phase 3 Code Pilot (isolated, never in default pipeline)
```bash
python -m lgds.phase3_code_pilot.y_representation_pilot --run
```

## Architecture Highlights

### One Loss, Seven Conditions (Ground Rule 1)
All conditions **A, A′, B, C, C′, D, E** run through `lgds/training/loss.py:compute_lgds_loss` — a **single parameterized loss function**. Conditions differ only via YAML config in `lgds/configs/conditions/`:

| Condition | `mu_scheme` | `r_source` | Key Difference |
|-----------|-------------|------------|----------------|
| A | `entropy` | `teacher` | Central hypothesis |
| A′ | `entropy` + `rho_schedule=ramp` | `teacher` | Monotonic rho ramp; rho=1 ≡ A |
| B | `entropy` | `teacher` | Same loss as A; HRM block instead of flat |
| C | `zero` | `final_label` | Deep supervision (repeat `l_final` every step) |
| C′ | `entropy` | `shuffled` | Token-shuffled `r_t` preserving length/freq/H |
| D | `single_step` | `teacher_hidden` | One step at `t†=ceil(T/2)`; L2/L1 vs teacher hidden |
| E | `uniform` \| `entropy` \| `cgar` (3 runs) | `teacher` | Comparators for lambda_t claim |

### Detached-Gradient Recursion (PDF Def 3.1)
`lgds/models/lgds_stack.py:forward()` detaches `z` and `x_latent` at every step > 1:
```python
z_in = z.detach() if (self.detach_inputs and step > 1) else z
z = self.recursive_block(z_in, x_latent.detach() if self.detach_inputs else x_latent)
```
This severs the product of Jacobians, removing the `L^k` exponential gradient decay. Tests in `test_param_counts.py` verify:
- Late-step loss **does not** backprop to `phi_theta`/`W_proj` under detachment
- Step-1 loss **does** train `phi_theta` (z0 is a genuine input)
- `detach_inputs=False` recovers full backprop (Proposition 4.3)

### Exact Parameter Accounting
`lgds/resources/param_count.py` computes exact integers (no torch). At `d_model=2048`:
| Component | Params |
|-----------|--------|
| `phi_theta` (W0) | 1,049,600 |
| `W_proj` | 2,098,176 |
| `f_theta` | 12,588,032 |
| `g_theta` | 25,190,400 |
| **Total** | **40,926,208** |

`tests/test_param_counts.py` asserts these **exactly**. The real `d_model` is read from Qwen3-1.7B config at runtime (not hardcoded).

### Resource Guardrail (Risk 8.1)
`train.py` refuses runs > 2000 steps unless `configs/resource_assumptions.yaml` has a **current, non-synthetic MEASURED profile** matching the runtime fingerprint (backbone, `d_model`, `T`). The profile is produced by `resources/profile_run.py` and written back to the YAML.

### Phase 2 Gate (Go/No-Go)
Conditions B, D, E are gated in `train.py`:
- Must have go/no-go PASS (A or A′ separates from C′ by > C′-seed-variance across 3 seeds)
- `--override-go` forces but logs loudly and must be reported

## Key Directories

```
lgds/
├── configs/
│   ├── architecture.yaml           # Exact dimensions, frozen backbone config
│   ├── conditions/                 # A.yaml ... E.yaml — loss + model config only
│   └── resource_assumptions.yaml   # Every field tagged # ASSUMED or # MEASURED
├── models/
│   ├── init_projection.py          # phi_theta + W_proj
│   ├── recursive_block.py          # f_theta (flat)
│   ├── hrm_block.py                # f_theta for Condition B
│   ├── decode_head.py              # g_theta (step-indexed, shared W_v)
│   └── lgds_stack.py               # Assembled stack with detached recursion
├── data/
│   ├── datasets.py                 # GSM8K/MATH loaders, record encoding
│   ├── teacher_generate.py         # 8 rollouts/target, verifier filtering
│   ├── verifier_math.py            # GSM8K numeric, MATH symbolic
│   ├── verifier_arc.py             # ARC exact grid match
│   ├── build_restricted_vocab.py   # |Sigma|=8192 from retained corpus
│   ├── shuffle_control.py          # C' token-permutation preserving len/freq/H
│   └── audit_sample.py             # 5% human-audit export
├── training/
│   ├── loss.py                     # THE single compute_lgds_loss
│   ├── lambda_schedules.py         # mu_t: entropy (Eq 11), uniform, CGAR, etc.
│   ├── collate.py                  # Fixed-depth batch collation
│   └── train.py                    # Single entrypoint, condition via config
├── diagnostics/
│   ├── lipschitz_estimate.py       # Diagnostic 4.1(a)
│   ├── fixed_point_clustering.py   # Diagnostic 4.1(b)
│   └── go_no_go.py                 # Executable Phase 1 gate
├── resources/
│   ├── param_count.py              # Exact arithmetic (tests assert exact)
│   ├── flops_estimate.py           # C_example(T) from PDF Eq 15/16
│   ├── profile_run.py              # Required before full launch
│   └── guardrail.py                # Enforces MEASURED profile
├── phase3_code_pilot/              # ISOLATED — never imported by default pipeline
│   ├── README_UNRESOLVED.md        # Documents the y-representation problem
│   └── y_representation_pilot.py   # Warning + coverage report + smoke pass
└── tests/                          # 70 passing tests
```

## Important Files to Know

- **`lgds/config.py`** — Loads architecture, conditions (expands E into 3 runs), validates loss configs
- **`lgds/training/loss.py`** — Single `compute_lgds_loss` implementing unified Eq. 4
- **`lgds/training/lambda_schedules.py`** — `compute_mu_t` for all schemes
- **`lgds/models/lgds_stack.py`** — Forward pass with detached gradients
- **`lgds/resources/guardrail.py`** — Checks MEASURED profile before full-scale launch

## Current Status (from README.md)

| Phase | Status |
|-------|--------|
| Phase 0 — scaffold, architecture, exact params, configs | DONE (tested) |
| Phase 1a — math data pipeline (GSM8K/MATH, teacher gen, verifiers, vocab, audit, C') | DONE (tested) |
| Phase 1b — unified loss + Conditions A/A'/B/C/C'/D/E, trainer, guardrail | DONE (tested) |
| Phase 1c — diagnostics (Lipschitz, fixed-point clustering, go/no-go) | DONE (tested) |
| Phase 1d — real runs on GSM8K+MATH (3 seeds, T sweep) | NOT RUN — needs GPU + profile_run then train.py |
| Phase 2 — Conditions B/D/E, ARC-AGI-1/2, GRPO | GATED on go/no-go PASS |
| Phase 3 — HumanEval code pilot | ISOLATED; y-representation UNRESOLVED |

## Ground Rules (from claude-code-prompt.md)

1. **One loss, seven configs** — never write condition-specific training loops
2. **Condition C′ is critical** — not optional; makes Control A's result meaningful
3. **Phase 3 is unresolved** — never integrate into default pipeline; pilot prints warning first
4. **Go/No-Go is executable logic** — not a comment; `diagnostics/go_no_go.py` emits PASS/FAIL with numbers

## Development Notes

- **MATH dataset** requires HF auth (`competition_math`); use `HuggingFaceH4/MATH-500` for eval split
- **gamma** (Eq. 11) is a sweep parameter — intentionally no default value
- **Restricted vocabulary** is built from retained teacher traces, not assumed to exist
- **Teacher generation** uses 8 rollouts per intermediate target; `H(r_t)` is pooled estimate
- **C' shuffle control** must preserve token length, frequency distribution, and entropy exactly