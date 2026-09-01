# TRACEABILITY — PDF spec -> code map

Cross-reference from the research proposal (`lgds.pdf`) and implementation spec
(`claude-code-prompt.md`) to the code that implements each part. Section/equation
numbers follow the numbering used in `PLAN.md`; exact PDF line numbers are not
reproduced here (treat the mapping as module-level).

## Architecture

| Spec | Code |
|---|---|
| Frozen Qwen3-1.7B backbone, `d_model` from runtime config (PDF Sec 7.2) | `lgds/models/backbone.py`, `lgds/config.py:load_architecture` |
| `W_proj` 1024xd_model (Sec 5.2) | `lgds/models/init_projection.py` |
| `phi_theta` = `W0` 1024x1024 (Sec 5.2) | `lgds/models/init_projection.py:InitProjection` |
| `f_theta` 2-layer MLP (Sec 5.2) | `lgds/models/recursive_block.py` |
| `g_theta` with `W_e`, `W_v` (Sec 5.2) | `lgds/models/decode_head.py` |
| Step-indexed decode head (one `W_v` per step or shared index) | `lgds/models/decode_head.py:DecodeHead` |
| Recursion with detached gradients (Def 3.1) | `lgds/models/lgds_stack.py:forward` (`detach_inputs`) |
| HRM block (Condition B) | `lgds/models/hrm_block.py` |
| Exact param accounting 40,926,208 (Sec 5.2) | `lgds/resources/param_count.py:param_count` + `assert_exact_counts` |
| FLOPs estimate `C_example(T)`, T in 1..8 (Eq. 15/16) | `lgds/resources/flops_estimate.py` |
| Restricted vocab `|Sigma|=8192` (Sec 5.2/7.3) | `lgds/data/build_restricted_vocab.py` |

## Loss and conditions

| Spec | Code |
|---|---|
| Unified loss Eq. 4: `l_final + sum_t mu_t l_lang_t` (Sec 5.3) | `lgds/training/loss.py:compute_lgds_loss` |
| Masked per-step CE | `lgds/training/loss.py:masked_token_ce` |
| `mu_t` schedules: entropy Eq. 11, uniform, CGAR, single-step | `lgds/training/lambda_schedules.py:compute_mu_t` |
| `lambda_t = exp(gamma*H)/sum exp(gamma*H)` (Eq. 11) | `lgds/training/lambda_schedules.py` |
| A: entropy `lambda_t`, teacher `r_t` | `lgds/configs/conditions/A.yaml` |
| A': rho ramp `rho_t*lambda_t`; rho=1 == A | `lgds/configs/conditions/Aprime.yaml`, `lambda_schedules.py:rho_schedule` |
| B: same loss as A, HRM model | `lgds/configs/conditions/B.yaml`, `lgds/models/hrm_block.py` |
| C: mu=0, deep supervision | `lgds/configs/conditions/C.yaml`, `loss.py:final_loss_every_step` |
| C': entropy lambda, shuffled `r_t` | `lgds/configs/conditions/Cprime.yaml`, `lgds/data/shuffle_control.py`, `loss.py:r_source=shuffled` |
| D: single step t*=ceil(T/2), L2/L1 vs teacher hidden | `lgds/configs/conditions/D.yaml`, `loss.py:r_source=teacher_hidden` |
| E: three sub-runs uniform/entropy/CGAR | `lgds/configs/conditions/E.yaml`, `config.py:expand_condition_e` |

## Data pipeline (Sec 8.3 / prompt Sec 4)

| Spec | Code |
|---|---|
| GSM8K / MATH loaders | `lgds/data/datasets.py:load_gsm8k`, `load_math`, `load_math500` |
| Teacher generates 8 rollouts/target, `Hhat(r_t)` pooled | `lgds/data/teacher_generate.py` |
| Filter by full verifier agreement | `lgds/data/teacher_generate.py:retain_by_verifier` |
| Verifiers: GSM8K numeric, MATH symbolic | `lgds/data/verifier_math.py` |
| 5% human-audit export | `lgds/data/audit_sample.py` |
| Restricted vocab from retained corpus (Sec 7.3) | `lgds/data/build_restricted_vocab.py:build_restricted_vocab` |
| C' exact token permutation (length/freq/H preserved) | `lgds/data/shuffle_control.py` |
| Fixed-depth collation, C' fallback = `r_t` | `lgds/training/collate.py` |

## Diagnostics and go/no-go (Sec 4.5, Sec 6.6)

| Spec | Code |
|---|---|
| Diagnostic 4.1(a) local Lipschitz estimate | `lgds/diagnostics/lipschitz_estimate.py:estimate_local_lipschitz` |
| Diagnostic 4.1(b) fixed-point clustering / basins | `lgds/diagnostics/fixed_point_clustering.py:fixed_point_clustering` |
| Executable go/no-go (Sec 6.6): A/A' vs C' separation | `lgds/diagnostics/go_no_go.py:go_no_go` |
| Phase-2 gate (B/D/E require go/no-go PASS) | `lgds/training/train.py` |

## Resource guardrail (Sec 8, Risk 8.1 / prompt Sec 6)

| Spec | Code |
|---|---|
| ASSUMED/MEASURED tagged resource config | `lgds/configs/resource_assumptions.yaml` |
| `profile_run` measures MFU/flops/wallclock/memory | `lgds/resources/profile_run.py:run_profile` |
| Full-scale launches refused without current MEASURED profile | `lgds/resources/guardrail.py:check_full_run_allowed` |
| Synthetic profiles refused; config-staleness check; fingerprint check | `lgds/resources/guardrail.py` |

## Phase 3 (code pilot, isolated — rule 3)

| Spec | Code |
|---|---|
| Unresolved y-representation documentation | `lgds/phase3_code_pilot/README_UNRESOLVED.md` |
| Warning-before-run pilot + coverage analysis + smoke pass | `lgds/phase3_code_pilot/y_representation_pilot.py` |
| Never imported by the default pipeline | (`lgds/training/*` has no phase3 imports) |

## Tests

| Area | File |
|---|---|
| Exact param counts | `lgds/tests/test_param_counts.py` |
| FLOPs estimates | `lgds/tests/test_flops_estimate.py` |
| Config loading + Condition E expansion | `lgds/tests/test_configs.py` |
| One-loss/seven-conditions sharing | `lgds/tests/test_loss_conditions_share_path.py` |
| Verifiers | `lgds/tests/test_verifier_math.py` |
| Restricted vocab | `lgds/tests/test_restricted_vocab.py` |
| Teacher generation | `lgds/tests/test_teacher_generate.py` |
| C' shuffle control | `lgds/tests/test_shuffle_control_matches_distribution.py` |
| Diagnostics + go/no-go | `lgds/tests/test_diagnostics.py` |
| Resource guardrail | `lgds/tests/test_guardrail.py` |
| Phase 3 pilot | `lgds/tests/test_phase3_pilot.py` |
