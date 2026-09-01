# Phase 3 Code Pilot — the unresolved y-representation problem

> Status: **UNRESOLVED.** This pilot is isolated from the default LGDS pipeline
> (rule 3). It exists to *quantify* the problem, not to paper over it.

## What the problem is

The LGDS objective (PDF Eq. 4, prompt Sec 3) needs, for every recursion step
`t`, a **discrete teacher target `r_t` drawn from the restricted vocabulary
`|Sigma| = 8192`**. The whole math pipeline (Phase 1) gets this for free:

- `r_t` = token string of the teacher's step reasoning, encoded into Sigma;
- the final target `y` = the teacher's boxed answer, also in Sigma.

For code, both of these break:

1. **Sigma coverage.** A vocabulary built from the most frequent subword tokens
   of natural-language reasoning traces does not survive contact with code.
   Program text is dominated by identifiers, string literals, operators and
   indentation — the OOV rate under a frequency-restricted 8192-token vocab is
   high, and every OOV token is silently mapped to `id 1` (UNK), destroying the
   very structure the recursion is supposed to carry forward.

2. **What is `y_t`?** The final supervision for code is *execution*
   (HumanEval `pass@1` on hidden unit tests), not a token sequence. There is no
   canonical "final answer" in Sigma. So `l_final(y, y_hat)` in Eq. 4 has no
   well-defined `y` for the code domain.

3. **What is a "step"?** Math steps are self-contained reasoning chunks
   (`"2x = 10"`, `"x = 5"`). Code "reasoning" is program structure: imports,
   helper definitions, a loop that is correct only as a whole. A per-token
   `l_lang(g_theta(z_t), r_t)` over subword tokens does not reward the unit-test
   outcome the benchmark actually measures.

## Options considered (and why not silently chosen)

| Option | Pros | Cons |
| --- | --- | --- |
| Code-specific Sigma (tokens re-ranked on code corpus) | better OOV | still loses string literals/indent; still no execution signal |
| `r_t` = AST node token (source, not subwords) | structure preserved | AST serialization differs from Qwen3 tokenization; no step decomposition |
| `y` = test-result signal (0/1 pass) replacing `l_final` | matches benchmark | breaks Eq. 4 form; the recursion has nothing token-graded to learn at `t` |
| Keep token-CE but add RL (GRPO, prompt Sec 7) on pass@1 | matches benchmark + keeps LGDS form | out of Phase 3 scope; needs the step-level reward shaping to be defined |
| Skip code entirely | safe | the prompt's Condition E (CGAR) explicitly uses HumanEval, so code is in scope |

None of these is obviously correct, and **picking one silently would violate
rule 0** (PDF as spec) and rule 3 (isolated pilot). So the pilot stays
unresolved and instead **measures** the gap on every invocation.

## What this pilot does

- Prints the unresolved-y-representation warning **before any run**.
- Default mode: loads HumanEval problems (offline fallback sample if the HF
  dataset or tokenizer is unavailable) and produces a **coverage report**:
  OOV rate of code under the frequency-restricted Sigma, structural tokens
  lost (braces, newline/indent, string quotes, operators), and the pass@1-vs-
  token-CE supervision mismatch, stated explicitly.
- `--run`: after the warning, runs a small smoke pass through the unified
  loss on code-derived tokens so the LGDS machinery is exercised end-to-end on
  the pilot, with the coverage numbers printed alongside. **It is never
  invoked by the default pipeline** (`lgds/training/` never imports this
  module).

## What it does NOT do

- Does not train a real code model.
- Does not feed code data into `train.py`.
- Does not silently choose a y-representation.

## Next steps (when someone decides to resolve it)

1. Decide `y`: execution pass@1 signal via GRPO-style reward, keeping Eq. 4's
   step-wise `l_lang` (preferred direction, matches prompt Sec 7).
2. Decide `r_t`: code-ranked Sigma + lossless fallback for literals/indent.
3. Re-run this pilot's coverage report; require the OOV rate to be near the
   math-pipeline level before the pilot is considered viable.
4. Only then promote the pilot into Phase 2-style gated training.
