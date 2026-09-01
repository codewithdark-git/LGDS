"""Go/no-go criterion (PDF Sec 6.6, prompt ground rule 4).

Phase 1 is judged complete when Conditions A, A', C, C' have been run to
convergence on GSM8K and MATH under matched compute. The go/no-go test is:

    If neither A nor A' separates clearly from C' -- defined as a difference
    exceeding the C'-versus-C' variance across three random seeds -- the LGDS
    hypothesis is not supported for the math domain.

This is REAL executable logic, not a comment: it consumes per-seed results and
emits PASS/FAIL with the actual numbers. The seed-to-seed spread of C' is the
threshold; ``threshold_mode`` selects std (default; the "variance across three
random seeds" reading) or raw variance. train.py uses the JSON output of this
module as the Phase 2 gate.
"""
from __future__ import annotations

import argparse
import json
import statistics


def _stats(values: list[float]) -> tuple[float, float, float]:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd, sd * sd


def go_no_go(
    results: dict,
    threshold_mode: str = "std",
    domains: tuple[str, ...] = ("gsm8k", "math"),
) -> dict:
    """Evaluate the Phase 1 go/no-go criterion.

    ``results``: {"A": {domain: [3 seed accs]}, "Aprime": {...}, "Cprime": {...}}.
    Returns a report dict with per-domain separation for A and A', the threshold,
    overall PASS/FAIL, and the actual numbers used.
    """
    if threshold_mode not in ("std", "variance"):
        raise ValueError("threshold_mode must be 'std' or 'variance'")
    cprime = results.get("Cprime", {})
    report = {
        "criterion": "A or A' separates from C' by more than C'-vs-C' seed spread",
        "threshold_mode": threshold_mode,
        "domains": {},
        "pass": False,
    }
    separated_any = False
    for dom in domains:
        ca = results.get("A", {}).get(dom)
        cap = results.get("Aprime", {}).get(dom)
        cc = cprime.get(dom)
        if ca is None or cc is None:
            report["domains"][dom] = {"error": f"missing A or Cprime results for {dom}"}
            continue
        c_mean, c_sd, c_var = _stats(cc)
        threshold = c_var if threshold_mode == "variance" else c_sd
        entry = {"cprime_mean": c_mean, "cprime_seed_sd": c_sd,
                 "cprime_seed_variance": c_var, "threshold": threshold}
        for name, cond in (("A", ca), ("Aprime", cap)):
            if cond is None:
                entry[f"{name}_decision"] = "missing"
                continue
            mean = statistics.mean(cond)
            diff = mean - c_mean
            entry[f"{name}_mean"] = mean
            entry[f"{name}_diff_vs_cprime"] = diff
            entry[f"{name}_separates"] = abs(diff) > threshold
        a_sep = entry.get("A_separates", False)
        ap_sep = entry.get("Aprime_separates", False)
        entry["domain_separates"] = bool(a_sep or ap_sep)
        separated_any = separated_any or entry["domain_separates"]
        report["domains"][dom] = entry

    report["pass"] = separated_any
    report["statement"] = (
        "LGDS hypothesis SUPPORTED for the math domain (A or A' separates from C')."
        if separated_any else
        "LGDS hypothesis NOT supported for the math domain: neither A nor A' "
        "separates from C' by more than C'-vs-C' seed spread. Any apparent benefit "
        "of LGDS must be reported as a perturbation effect rather than evidence for "
        "the curriculum-structure hypothesis."
    )
    return report


def print_report(report: dict) -> None:
    print(f"go/no-go criterion: {report['criterion']} (threshold_mode={report['threshold_mode']})")
    for dom, entry in report["domains"].items():
        if "error" in entry:
            print(f"  {dom}: {entry['error']}")
            continue
        print(f"  {dom}: C' mean={entry['cprime_mean']:.4f} seed_sd={entry['cprime_seed_sd']:.4f} "
              f"threshold={entry['threshold']:.4f}")
        for name in ("A", "Aprime"):
            if f"{name}_mean" in entry:
                print(f"    {name}: mean={entry[f'{name}_mean']:.4f} "
                      f"diff={entry[f'{name}_diff_vs_cprime']:+.4f} "
                      f"separates={entry[f'{name}_separates']}")
    print(f"RESULT: {'PASS' if report['pass'] else 'FAIL'}")
    print(report["statement"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 1 go/no-go (PDF Sec 6.6).")
    ap.add_argument("--results", required=True, help="JSON: {A: {dom: [3 accs]}, Aprime: ..., Cprime: ...}")
    ap.add_argument("--threshold-mode", default="std", choices=["std", "variance"])
    ap.add_argument("--out", default=None, help="write report JSON here (used by train.py gate)")
    args = ap.parse_args()
    with open(args.results) as f:
        results = json.load(f)
    report = go_no_go(results, threshold_mode=args.threshold_mode)
    print_report(report)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
