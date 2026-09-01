
## 0. Ground rules — read before writing any code

The attached PDF is the authoritative specification. Every dimension, parameter count, formula, and experimental condition below is copied from it with its equation/section number so you can cross-check directly instead of re-deriving anything from a paraphrase. If you think a number should change for practical reasons, stop and ask — do not silently round, simplify, or "improve" a value that was computed exactly in the source document.

Four rules that override normal build instincts:

1. **One loss implementation, seven configs — not seven scripts.** Conditions A, A′, B, C, C′, D, E (Table 8 in the PDF) must all be produced by the *same* training code path, differing only through the general per-step loss in Section 5.3 (μ_t) and its config. If you find yourself writing condition-specific training loops, stop — that's the bug. The entire point of the ablation is that conditions differ in exactly one specified way; copy-pasted near-duplicate scripts silently break that.
2. **Condition C′ is not optional and not decorative.** It is the control that makes Condition A's result mean anything (PDF Section 8.1, "Perturbation confound"). If C′ is missing, stubbed, or implemented loosely, the resulting codebase cannot support the claim the whole proposal is built around. Treat it as equal priority to Condition A, not as an afterthought.
3. **Phase 3 (code generation) is explicitly unresolved in the source document (PDF Section 12).** Do not write a code-generation training pipeline as if it were a peer to the math/ARC tracks. Build it only as an isolated, clearly-labeled pilot module that cannot be invoked by the default pipeline, and have it print the unresolved-$y$-representation warning from the PDF before running anything.
4. **The go/no-go criterion (PDF Section 6.6) must be real, executable logic** — a function that consumes Condition A, A′, and C′ results and outputs pass/fail against the stated threshold (difference exceeding C′-vs-C′ variance across 3 seeds) — not a comment or a README note.

---

## 1. Repository structure

```
lgds/
  configs/
    architecture.yaml          # exact dims, Section 1 below
    conditions/
      A.yaml  Aprime.yaml  B.yaml  C.yaml  Cprime.yaml  D.yaml  E.yaml
    resource_assumptions.yaml  # ASSUMED fields only, explicitly labeled — see Section 6
  models/
    recursive_block.py         # f_theta
    decode_head.py              # g_theta
    init_projection.py          # phi_theta, W_proj
    hrm_block.py                 # for Condition B only
  data/
    teacher_generate.py         # intermediate target generation, 8 rollouts/target
    verifier_math.py  verifier_arc.py
    audit_sample.py             # 5% human-audit sampling per PDF Section 8.4
    shuffle_control.py          # generates C' targets — token-shuffled, length- and
                                 # frequency-matched, see Section 3 below
  training/
    loss.py                     # THE single parameterized loss, Eq. in Section 5.3
    lambda_schedules.py         # uniform, entropy-weighted (Eq. 13), CGAR reimpl.
    train.py                    # one entrypoint, condition selected via config
  diagnostics/
    lipschitz_estimate.py       # Diagnostic 4.1, part (a)
    fixed_point_clustering.py   # Diagnostic 4.1, part (b)
    go_no_go.py                 # Section 6.6, executable
  resources/
    param_count.py              # exact arithmetic, must assert == 40,926,208
    flops_estimate.py           # Eq. in Section 8.2, C_example formula
    profile_run.py              # REQUIRED before any full-scale launch — see Section 6
  phase3_code_pilot/            # isolated; see rule 3 above
    README_UNRESOLVED.md
    y_representation_pilot.py
  tests/
    test_param_counts.py
    test_loss_conditions_share_path.py
    test_shuffle_control_matches_distribution.py
  TRACEABILITY.md               # PDF section/eq -> code file, see Section 7
  README.md                     # must state honestly what is and isn't implemented
```

---

## 2. Exact architecture (PDF Section 5.2, Eq. 6–10)

Do not change these unless you flag it first.

- Shared latent dimension: `d_z = 1024`
- `f_theta` (recursive block): 2-layer MLP, hidden expansion `h = 4096`, input = concat(z_t, x) ∈ R^2048
  - `W1 ∈ R^{4096×2048}`, `b1 ∈ R^4096`, `W2 ∈ R^{1024×4096}`, `b2 ∈ R^1024`
  - Parameter count: **12,588,032** — write a test asserting this exactly.
- `g_theta` (decode head): fixed-length, non-autoregressive, `L_max = 16` tokens, restricted vocabulary `|Σ| = 8192`
  - Expansion: `W_e ∈ R^{16384×1024}`, `b_e ∈ R^16384` → 16,793,600 params
  - Shared vocab projection: `W_v ∈ R^{8192×1024}`, `b_v ∈ R^8192` → 8,396,800 params
  - Total: **25,190,400** — test this exactly.
- `phi_theta` (init): `W_0 ∈ R^{1024×1024}`, `b_0 ∈ R^1024` → **1,049,600**
- `W_proj` (backbone → latent): `R^{1024×d_model}` where `d_model` is read from the actual loaded Qwen3-1.7B config at runtime, **not hardcoded to the PDF's illustrative 2048** — the PDF flags this explicitly as needing confirmation against the real config (Section 7.1). Compute the parameter count from whatever `d_model` the loaded model actually reports.
- **Total trainable parameters must equal 40,926,208 when `d_model = 2048`** (the PDF's illustrative value). Write `tests/test_param_counts.py` to assert this at that value, and separately log the actual count at whatever real `d_model` Qwen3-1.7B turns out to have, printing both so the discrepancy (if any) is visible rather than silently absorbed.

Backbone: Qwen3-1.7B, **frozen by default** (PDF Section 7.2). Do not fine-tune backbone layers unless a config explicitly sets `backbone_mode: partial_finetune`, which is a Phase 2 option, not default.

Restricted vocabulary `Σ`: the 8192 most frequent subword tokens, under Qwen3's own tokenizer, computed from the teacher-generated training corpus — build this as a preprocessing step (`data/build_restricted_vocab.py`), not assumed to exist.

---

## 3. The unified loss (PDF Section 5.3, plus Table 8)

Implement exactly this general form, with every condition below expressed as config on top of it — do not implement any condition as a separate loss function:

```
L(theta; x, y, r) = l_final(y, y_hat) + sum_{t=1}^{T} mu_t * l_lang(g_theta(z_t), r_t)
```

Condition → config mapping (do not deviate):

| Condition | `mu_t` | Notes |
|---|---|---|
| A | `lambda_t` for all t | Eq. 13, entropy-weighted, gamma as a tunable hyperparameter — the PDF leaves gamma unspecified; do not invent a "correct" value, expose it as a sweep parameter |
| A′ | `rho_t * lambda_t`, rho_t monotonically increasing in t, rho_1 ≈ 0 | Setting rho_t ≡ 1 must reduce to exactly Condition A — write a test for this |
| B | same as A, but `f_theta` replaced with the HRM block | Confirmatory only, not a novel claim — label it as such in logs |
| C | `mu_t = 0` for all t | Standard deep supervision: repeat `l_final` at every step instead |
| C′ | `mu_t = lambda_t` for all t, but `r_t` replaced by a token-shuffled permutation of itself | **Critical**: shuffling must preserve token length and token-frequency distribution exactly, so that `H(r_t)` and hence `lambda_t` are computed identically to Condition A — only semantic/syntactic structure differs. Verify this with `test_shuffle_control_matches_distribution.py`. |
| D | `mu_t = 0` except one `t_dagger = ceil(T/2)`, and `l_lang` at that step replaced by an L2/L1 distance penalty against a teacher hidden state, not cross-entropy against a prescribed sentence | This is the CODI-style comparator — no prescribed content at that step, only alignment |
| E | three sub-runs of Condition A with `lambda_t` swapped for: (i) uniform `1/T`, (ii) Eq. 13 entropy-weighted, (iii) CGAR's `w_t = lambda_cgar^(t-1) / Z` | Name the CGAR decay constant `lambda_cgar` in code, distinct from this proposal's per-step `lambda_t`, to avoid symbol collision |

`H(r_t)` (entropy driving Eq. 13) is estimated from **8 independent teacher rollouts per intermediate target**, exactly as specified — do not reduce this to save compute without flagging it.

---

## 4. Data pipeline (PDF Section 8.3)

1. Teacher generates `r_1, ..., r_T` per example, 8 rollouts each.
2. Filter: retain only traces with full agreement from the domain verifier (math equivalence for GSM8K/MATH, exact grid match for ARC).
3. Human-audit a 5% random sample of retained traces before large-scale training — implement this as a sampling + export step that produces a reviewable file, not a TODO.
4. Build the restricted vocabulary from the retained corpus (Section 2 above).
5. `shuffle_control.py` generates C′'s targets from the *same* retained r_t corpus — do not generate C′ data independently, or the length/frequency-matching guarantee breaks.

---

## 5. Diagnostics and go/no-go (PDF Section 4.6, Section 6.6)

- `lipschitz_estimate.py`: finite-difference perturbation of `f_theta(·, x)` along the empirical trajectory on a held-out sample, per Diagnostic 4.1(a).
- `fixed_point_clustering.py`: implement the trajectory-clustering check referenced in PDF Section 4.6, citing Ren & Liu's method (arXiv:2601.10679) — cluster final-state trajectories across many inputs/seeds and report whether multiple basins are found.
- `go_no_go.py`: given completed results for Conditions A, A′, and C′ across 3 seeds each, compute whether A or A′ separates from C′ by more than the C′-seed-to-seed variance. Output a clear PASS/FAIL with the actual numbers, not just a boolean. This function is what Phase 2 should be gated on — do not let a training script proceed to Conditions B/D/E without this returning PASS, or make the override explicit and logged if the user forces it.

---

## 6. Resources — keep the exact/estimated boundary visible in code, not just in the PDF

- `param_count.py`: pure arithmetic, no assumptions, matches Section 2 above exactly.
- `flops_estimate.py`: implement `C_example ≈ 2*N_backbone + 6*T*N_new` (PDF Eq. in Section 8.2) as a function of `T`, so it can be evaluated at every `T` in `{1,...,8}`, not hardcoded to the PDF's illustrative `T=6`.
- `configs/resource_assumptions.yaml`: every field must be tagged `# ASSUMED` or `# MEASURED`. Fields like assumed MFU, assumed `D` (training exposures) start as `ASSUMED` with the PDF's placeholder values; they only become `MEASURED` after `profile_run.py` actually runs and writes results back into this file.
- `profile_run.py`: runs 100–1000 real training steps and measures actual achieved FLOPs/sec, wall-clock per step, and peak memory. **`train.py` must refuse to launch a full-scale run (above some small step threshold, e.g. 2000 steps) unless `resource_assumptions.yaml` shows `MEASURED` MFU from a profiling run newer than the current config** — this operationalizes PDF Risk 8.1 ("the FLOPs estimate is a lower bound, not a schedule") as an actual guardrail instead of a warning nobody reads.

---

## 7. Traceability and honesty in the README

Produce `TRACEABILITY.md` mapping every PDF section/theorem/equation to the file(s) implementing it, e.g.:

```
PDF Theorem 4.2 (Banach fixed point)      -> diagnostics/lipschitz_estimate.py, fixed_point_clustering.py
PDF Eq. 10 (total param count)            -> resources/param_count.py, tests/test_param_counts.py
PDF Table 8 (conditions)                  -> training/loss.py, configs/conditions/*.yaml
PDF Section 6.6 (go/no-go)                -> diagnostics/go_no_go.py
PDF Section 12 (code y-representation)    -> phase3_code_pilot/ (isolated, gated)
```

`README.md` must state plainly, near the top, which phases/conditions are implemented, which are stubs, and which are intentionally not built (Phase 3, by default). Do not let the README claim more completeness than the code has — that dishonesty is exactly what the source proposal was written to avoid, and it would be a strange place for it to reappear.

---

## 8. How to proceed

Work in the phase order the PDF uses: scaffold + architecture + param-count test first; then the data pipeline; then the unified loss and Conditions A/A′/C/C′ together (not A alone); then diagnostics and go/no-go wired to real results. Stop and summarize what's built and what's left after each phase rather than attempting the entire repository in one pass — flag anywhere you had to guess at something the PDF didn't fully specify (there are a few, e.g. gamma's value, the exact `d_model`) instead of picking a value silently. Do not start Phase 2 (Conditions B/D/E, ARC domain) until Phase 1 is real and runnable, and do not touch `phase3_code_pilot/` unless explicitly asked to in a later message.
