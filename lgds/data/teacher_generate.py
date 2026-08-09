"""Teacher trace generation (PDF Sec 6.4, prompt Sec 4).

For each example the teacher generates a depth-indexed reasoning trace
r_1, ..., r_T, and we run 8 independent rollouts per example so the per-step
entropy H(r_t) (Eq. 11) can be estimated from the empirical token distribution.
Traces are retained only when their extracted final answer agrees with the
domain verifier.

The default teacher is the Qwen3-1.7B backbone itself (shares the tokenizer, so
the restricted vocabulary and entropy estimates come from the same distribution
the decode head must learn); a different teacher can be supplied as long as it is
a causal LM with the same tokenizer.

NOTE: per prompt Sec 4 step 1, the 8-rollout budget is a specification, not a
suggestion -- do not reduce it to save compute without flagging it.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .verifier_math import math_answer_equivalent

_STEP_RE = re.compile(r"^Step\s+(\d+)\s*:\s*(.*)$", re.IGNORECASE)
_ANSWER_RE = re.compile(r"^(?:Final\s+answer\s*:\s*|Final\s+answer\s+)([^\n]+)$", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")

TEACHER_TEMPLATE = (
    "Solve the following {domain} problem step by step.\n"
    "Write each step on its own line, prefixed with \"Step k:\".\n"
    'End with a line "Final answer: " followed by the numerical answer.\n\n'
    "Problem: {problem}\n"
)

DEFAULT_ROLLOUTS = 8  # PDF Sec 5.4 / 6.4: eight rollouts per intermediate target


@dataclass
class TeacherRollout:
    steps: list[str] = field(default_factory=list)
    token_strings: list[list[str]] = field(default_factory=list)
    final_answer: str = ""
    raw: str = ""


@dataclass
class TeacherConfig:
    n_rollouts: int = DEFAULT_ROLLOUTS
    t_max: int = 8
    l_max: int = 16
    max_new_tokens: int = 256
    temperature: float = 0.8
    seed: int = 0


def build_prompt(problem: str, domain: str = "math") -> str:
    return TEACHER_TEMPLATE.format(domain=domain, problem=problem)


def parse_trace(text: str, t_max: int, l_max: int, tokenizer) -> TeacherRollout | None:
    """Parse a teacher generation into (steps, token strings, final answer).

    ``l_max`` truncates each step to at most that many tokens. Returns None if no
    steps could be parsed or no final answer was produced.
    """
    # Template instruction lines to skip if model repeats them
    template_instructions = {
        "solve the following",
        "write each step on its own line",
        'prefixed with "step k:"',
        'end with a line "final answer:"',
        'followed by the numerical answer',
        "problem:",
    }

    steps: list[str] = []
    token_strings: list[list[str]] = []
    final_answer = ""
    final_answer_candidates = []  # Collect all final answer candidates

    for line in text.splitlines():
        line_stripped = line.strip()
        line_lower = line_stripped.lower()

        # Skip template instruction lines if model repeats them
        if any(inst in line_lower for inst in template_instructions):
            continue

        # Skip empty lines
        if not line_stripped:
            continue

        # Skip markdown-style "**" prefix lines (like "Step 1:**")
        if line_stripped.startswith("**") or line_lower.startswith("**"):
            line_stripped = line_stripped.lstrip("*").strip()
            line_lower = line_stripped.lower()
            if not line_stripped:
                continue

        m = _STEP_RE.match(line_stripped)
        if m:
            content = m.group(2).strip()
            # Remove duplicate "Step k:" prefix if model repeats it (e.g., "Step 1: Step 1: content")
            content = re.sub(r"^Step\s+\d+\s*:\s*", "", content, flags=re.IGNORECASE).strip()
            # Also remove any leading step number artifacts
            content = re.sub(r"^\d+\s*[\.:]\s*", "", content).strip()
            if content:
                toks = tokenizer.tokenize(content)[:l_max]
                if toks:
                    steps.append(content)
                    token_strings.append(toks)
            continue

        # Try "Final answer: X" or "Final answer X" format
        m = _ANSWER_RE.match(line_stripped)
        if m:
            candidate = m.group(1).strip()
            if candidate:
                final_answer_candidates.append(candidate)
            continue

        # Also check for \boxed{...} anywhere in the line
        m = _BOXED_RE.search(line_stripped)
        if m:
            candidate = m.group(1).strip()
            if candidate:
                final_answer_candidates.append(candidate)

    # Use the last non-empty final answer candidate
    if final_answer_candidates:
        final_answer = final_answer_candidates[-1]

    if not steps or not final_answer:
        # DEBUG: Print raw text when parsing fails
        print(f"[DEBUG parse_trace] Failed to parse. Steps={len(steps)}, final_answer='{final_answer}'")
        print(f"[DEBUG parse_trace] Raw text (first 500 chars):\n{text[:500]}")
        return None

    # If we have more steps than t_max, truncate but keep final answer
    steps = steps[:t_max]
    token_strings = token_strings[:t_max]
    return TeacherRollout(steps=steps, token_strings=token_strings,
                          final_answer=final_answer, raw=text)


def generate_traces(
    model,
    tokenizer,
    examples: list[dict],
    config: TeacherConfig | None = None,
    domain: str = "math",
    batch_size: int = 1,
) -> dict[str, list[TeacherRollout]]:
    """Generate ``n_rollouts`` traces per example. Returns {example_id: [rollouts]}."""
    config = config or TeacherConfig()

    # Set padding side to left for decoder-only models
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    grouped: dict[str, list[TeacherRollout]] = {}

    # Process in batches to avoid OOM
    for i in range(0, len(examples), batch_size):
        batch_examples = examples[i:i + batch_size]
        prompts = [build_prompt(ex["problem"], domain) for ex in batch_examples]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        encoded = {k: v.to(model.device) for k, v in encoded.items()}
        print(f"Batch {i//batch_size + 1}: {len(batch_examples)} examples, input_ids shape {encoded['input_ids'].shape}", flush=True)
        outputs = model.generate(
            **encoded,
            max_new_tokens=config.max_new_tokens,
            do_sample=True,
            temperature=config.temperature,
            num_return_sequences=config.n_rollouts,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id,
        )
        print(f"Batch {i//batch_size + 1}: generated {outputs.shape[0]} sequences of length {outputs.shape[1]}", flush=True)
        # outputs has shape (n_examples * n_rollouts, seq); group back per example.
        # Slice off prompt tokens to decode only generated text
        prompt_len = encoded['input_ids'].shape[1]
        generated_tokens = outputs[:, prompt_len:]
        full_texts = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        for j, ex in enumerate(batch_examples):
            rollouts = []
            for k in range(config.n_rollouts):
                raw = full_texts[j * config.n_rollouts + k]
                # DEBUG: Print first rollout of first example to see format
                if i == 0 and j == 0 and k == 0:
                    print(f"[DEBUG] First rollout raw output (first 1000 chars):\n{raw[:1000]}", flush=True)
                parsed = parse_trace(raw, config.t_max, config.l_max, tokenizer)
                if parsed is not None:
                    rollouts.append(parsed)
            grouped[ex["id"]] = rollouts
        print(f"Batch {i//batch_size + 1}: completed, {len(rollouts)} valid rollouts", flush=True)
    return grouped


def compute_step_entropies(rollouts: list[TeacherRollout], t_max: int) -> list[float]:
    """Empirical token entropy H(r_t) per step (Eq. 11), estimated over the
    teacher's token distribution from the 8 rollouts.

    Pooled-multiset estimator: H_t = -sum_w p(w) log p(w) over the tokens of
    step t across all rollouts. Because H_t depends only on token frequencies,
    a token-shuffled r_t (Condition C') yields the identical value.
    """
    entropies: list[float] = []
    for t in range(t_max):
        toks: list[str] = []
        for ro in rollouts:
            if t < len(ro.token_strings):
                toks.extend(ro.token_strings[t])
        if not toks:
            entropies.append(0.0)
            continue
        counts = Counter(toks)
        total = sum(counts.values())
        entropies.append(-sum((c / total) * math.log(c / total) for c in counts.values()))
    return entropies


def retain_by_verifier(
    rollouts: list[TeacherRollout],
    reference_answer: str,
    domain: str,
) -> list[TeacherRollout]:
    """Keep only traces whose extracted final answer agrees with the verifier."""
    from lgds.data.verifier_math import extract_gsm8k_answer, extract_math_answer

    # Extract canonical answer from reference solution
    if domain == "gsm8k":
        canonical_ref = extract_gsm8k_answer(reference_answer)
    elif domain == "math":
        canonical_ref = extract_math_answer(reference_answer)
    else:
        canonical_ref = reference_answer

    if canonical_ref is None:
        print(f"[DEBUG retain_by_verifier] Failed to extract canonical answer from reference: {reference_answer[:200]}")
        return []

    return [
        ro for ro in rollouts
        if ro.final_answer and math_answer_equivalent(ro.final_answer, canonical_ref, domain)
    ]


def build_records(
    examples: list[dict],
    rollouts: dict[str, list[TeacherRollout]],
    config: TeacherConfig,
    domain: str = "math",
) -> list[dict]:
    """Assemble retained training records from raw rollouts.

    Each record: id, domain, problem, final_answer (canonical, from the dataset),
    steps (text + token_strings, from the first verifier-passing trace), and
    entropies (estimated over ALL 8 rollouts, not just the retained one).
    Examples with no verifier-passing trace are dropped (filtering, PDF Sec 6.4).
    """
    records = []
    for ex in examples:
        ro_all = rollouts.get(ex["id"], [])
        if not ro_all:
            print(f"[DEBUG build_records] No rollouts for {ex['id']}")
            continue
        retained = retain_by_verifier(ro_all, ex["answer"], domain)
        if not retained:
            print(f"[DEBUG build_records] No verifier-passing rollouts for {ex['id']} (had {len(ro_all)} rollouts)")
            # Print first rollout for debugging
            if ro_all:
                print(f"  First rollout final_answer: '{ro_all[0].final_answer}'")
                print(f"  Reference answer: '{ex['answer']}'")
            continue
        ref = retained[0]
        T = len(ref.steps)
        entropies = compute_step_entropies(ro_all, config.t_max)[:T]
        records.append({
            "id": ex["id"],
            "domain": domain,
            "problem": ex["problem"],
            "final_answer": ex["answer"],
            "steps": [
                {"text": t, "token_strings": toks}
                for t, toks in zip(ref.steps, ref.token_strings)
            ],
            "entropies": entropies,
            "n_rollouts_retained": len(retained),
        })
    print(f"[DEBUG build_records] Total enriched records: {len(records)} / {len(examples)} examples")
    return records
