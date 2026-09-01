"""Single training entrypoint (prompt ground rule 1).

One training loop; the ablation condition is selected via config
(configs/conditions/*.yaml). Every condition A/A'/B/C/C'/D/E runs through this
same code path. The go/no-go gate (diagnostics/go_no_go.py) gates Phase 2
conditions B/D/E: train.py refuses them unless go/no-go has returned PASS or
``--override-go`` is passed explicitly (and then it logs the override loudly).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from lgds.config import load_architecture, load_condition, load_resource_assumptions
from lgds.resources.guardrail import check_full_run_allowed
from lgds.training.collate import collate_batch, filter_records_by_depth
from lgds.training.loss import LGDSLoss
from lgds.training.hf_config import HFConfig, WandbConfig
from lgds.training.hf_integration import HFIntegration
from lgds.training.architecture_hash import compute_architecture_hash

PHASE2_CONDITIONS = ("B", "D", "E")


def build_stack(arch: dict, d_model: int, device: str) -> torch.nn.Module:
    from lgds.models.lgds_stack import LGDSStack
    return LGDSStack(
        d_model=d_model,
        d_z=arch["latent"]["d_z"],
        hidden_expansion=arch["recursive_block"]["hidden_expansion"],
        l_max=arch["decode_head"]["l_max"],
        vocab_size=arch["decode_head"]["vocab_size"],
    ).to(device)


def resolve_gamma(loss_cfg: dict, gamma_arg: float | None) -> dict:
    cfg = dict(loss_cfg)
    if cfg["mu_scheme"] == "entropy":
        if cfg.get("gamma") is None:
            if gamma_arg is None:
                raise ValueError(
                    "mu_scheme=entropy needs a gamma (sweep parameter); pass --gamma "
                    "(the PDF deliberately leaves gamma unspecified)"
                )
            cfg["gamma"] = gamma_arg
    return cfg


def check_phase_gate(condition: str, go_no_go_result: dict | None, override: bool) -> None:
    if condition not in PHASE2_CONDITIONS:
        return
    passed = bool(go_no_go_result and go_no_go_result.get("pass"))
    if passed:
        print(f"[gate] Condition {condition}: go/no-go PASS, proceeding.")
    elif override:
        print(f"[gate] WARNING: Condition {condition} run with --override-go despite "
              f"go/no-go not PASSing. This override is logged and must be stated in any report.")
    else:
        raise SystemExit(
            f"[gate] Condition {condition} is Phase 2 and requires go/no-go PASS "
            f"(diagnostics/go_no_go.py). Use --override-go to force (logged)."
        )


def make_synthetic_batches(records, T, l_max, d_z, batch_size, n_batches, device):
    """Random pooled embeddings in place of a real backbone (smoke/profile mode)."""
    batches = []
    for i in range(n_batches):
        batch_recs = records[i * batch_size:(i + 1) * batch_size]
        if not batch_recs:
            break
        x = torch.randn(len(batch_recs), 2048, device=device)
        cb = collate_batch(batch_recs, T, l_max, d_z, has_teacher_hiddens=any(
            "teacher_hiddens" in r for r in batch_recs))
        batches.append((x, cb))
    return batches


def train_run(
    run_cfg: dict,
    args,
    hf_config: HFConfig | None = None,
    wandb_config: WandbConfig | None = None,
    go_result: dict | None = None,
) -> dict:
    device = args.device
    arch = load_architecture()
    d_model = args.d_model
    print(f"[run] condition={run_cfg['condition']} run_id={run_cfg['run_id']} "
          f"label={run_cfg.get('label', '')}")

    stack = build_stack(arch, d_model, device)
    loss_cfg = resolve_gamma(run_cfg["loss"], args.gamma)
    loss = LGDSLoss(loss_cfg)
    optimizer = torch.optim.Adam(stack.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in stack.parameters())
    print(f"[run] trainable params={n_params} (expect 40,926,208 at d_model=2048)")

    from lgds.data.datasets import load_records
    records = load_records(args.data)
    records = filter_records_by_depth(records, args.t_depth)
    if len(records) < args.batch_size:
        raise SystemExit(f"only {len(records)} records with >= {args.t_depth} steps; "
                         f"need at least batch_size={args.batch_size}")
    print(f"[run] using {len(records)} records at depth T={args.t_depth}")

    l_max = arch["decode_head"]["l_max"]
    d_z = arch["latent"]["d_z"]
    has_th = any("teacher_hiddens" in r for r in records)

    # go/no-go gate for Phase 2 conditions
    check_phase_gate(run_cfg["condition"], go_result, args.override_go)

    # --- HF/W&B Integration Setup ---
    hf_integration: HFIntegration | None = None
    if hf_config and wandb_config:
        # Use per-run config for naming (Condition E has multiple runs)
        run_hf_config = HFConfig.from_env(
            condition=args.condition,
            dataset=Path(args.data).stem.split('_')[0],
            run_id=run_cfg["run_id"],
            repo_id=args.hf_repo_id,  # None means auto from env
            retention_policy=args.retention_policy,
            keep_last_n=args.keep_last_n,
            keep_best_m=args.keep_best_m,
            metric_for_best=args.metric_for_best,
            auto_push=args.auto_push,
            push_final=not args.no_push_final,
            generate_model_card=not args.no_model_card,
        )
        run_wandb_config = WandbConfig.from_env(
            condition=args.condition,
            dataset=Path(args.data).stem.split('_')[0],
            run_id=run_cfg["run_id"],
            project=args.wandb_project,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
        )
        hf_integration = HFIntegration(run_hf_config, run_wandb_config)

        # Prepare full config dict for tracking
        full_config = {
            "condition": run_cfg["condition"],
            "run_id": run_cfg["run_id"],
            "loss": loss_cfg,
            "architecture": arch,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "t_depth": args.t_depth,
            "d_model": d_model,
            "device": args.device,
            "dataset": Path(args.data).stem.split('_')[0],
            "gamma": args.gamma,
            "seed": args.seed,
        }

        hf_integration.initialize(args.condition, d_model, full_config, stack)

        # Try auto-resume
        resumed, start_step, resume_metrics = hf_integration.try_resume(stack, optimizer)
        if resumed:
            print(f"[resume] Resumed from step {start_step} (arch_hash={resume_metrics.get('arch_hash', '?')[:8]})")
            step = start_step
        else:
            step = 0
    else:
        # Prepare full config dict for local tracking even without HF/W&B
        full_config = {
            "condition": run_cfg["condition"],
            "run_id": run_cfg["run_id"],
            "loss": loss_cfg,
            "architecture": arch,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "t_depth": args.t_depth,
            "d_model": d_model,
            "device": args.device,
            "dataset": Path(args.data).stem.split('_')[0],
            "gamma": args.gamma,
            "seed": args.seed,
        }
        step = 0

    batches = make_synthetic_batches(records, args.t_depth, l_max, d_z,
                                     args.batch_size, args.n_batches or args.steps, device)
    if not batches:
        raise SystemExit("no batches produced; check --data and --t-depth")

    losses = []
    start = time.perf_counter()
    while step < args.steps:
        for x, batch in batches:
            if step >= args.steps:
                break
            z_traj, step_logits = stack(x, t_max=args.t_depth)
            out = loss(z_traj=z_traj, step_logits=torch.stack(step_logits, 1),
                       final_target=batch["final_target"], r_targets=batch["r_targets"],
                       entropies=batch["entropies"],
                       shuffled_r_targets=batch["shuffled_r_targets"],
                       teacher_hiddens=batch["teacher_hiddens"])
            total = out["total"].mean()
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            step += 1

            # Log metrics to HF/W&B
            if hf_integration:
                hf_integration.log_metrics({
                    "train/loss": total.item(),
                    "train/final_loss": out['final_loss'].mean().item(),
                    "train/lang_loss": out['lang_loss'].mean().item(),
                }, step=step)

            if step % max(1, args.log_every) == 0 or step == args.steps:
                print(f"[train] step={step}/{args.steps} loss={total.item():.4f} "
                      f"final={out['final_loss'].mean().item():.4f} "
                      f"lang={out['lang_loss'].mean().item():.4f}")
            losses.append(total.item())

            # Periodic checkpoint
            if hf_integration and (step % args.checkpoint_every == 0 or step == args.steps):
                hf_integration.save_checkpoint(
                    model=stack,
                    optimizer=optimizer,
                    step=step,
                    metrics={
                        "train/loss": total.item(),
                        "train/final_loss": out['final_loss'].mean().item(),
                        "train/lang_loss": out['lang_loss'].mean().item(),
                    },
                    config=full_config,
                    is_best=False,  # Could track best eval loss
                )
    elapsed = time.perf_counter() - start

    # Finalize HF/W&B (push final model, model card, cleanup)
    if hf_integration:
        hf_integration.finalize(stack, full_config)

    # Local checkpoint (original behavior, kept for backward compatibility)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{run_cfg['run_id']}_checkpoint.pt")
    torch.save({"state_dict": stack.state_dict(), "config": run_cfg,
                "d_model": d_model, "steps": step}, ckpt_path)
    summary = {"run_id": run_cfg["run_id"], "condition": run_cfg["condition"],
               "steps": step, "final_loss": losses[-1] if losses else None,
               "wallclock_s": elapsed, "checkpoint": ckpt_path}
    with open(os.path.join(args.out_dir, f"{run_cfg['run_id']}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="LGDS training (one entrypoint, condition via config).")
    ap.add_argument("--condition", required=True, choices=["A", "Aprime", "B", "C", "Cprime", "D", "E"])
    ap.add_argument("--gamma", type=float, default=None,
                    help="entropy-temperature sweep parameter for mu_scheme=entropy (Eq. 11)")
    ap.add_argument("--data", required=True, help="processed records .jsonl")
    ap.add_argument("--t-depth", type=int, default=6, help="fixed recursion depth T (sweep in {1..8})")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d-model", type=int, default=2048)
    ap.add_argument("--n-batches", type=int, default=None,
                    help="cap synthetic batches (default: steps/batch_size)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--override-go", action="store_true",
                    help="force Phase 2 condition without go/no-go PASS (logged)")
    ap.add_argument("--go-no-go-result", default=None,
                    help="path to diagnostics go/no-go result json (for Phase 2 gate)")
    # HF Hub integration
    ap.add_argument("--no-hf", action="store_true", help="disable HF Hub integration")
    ap.add_argument("--hf-repo-id", default=None, help="HF repo ID (default: auto from env)")
    ap.add_argument("--retention-policy", default="keep_last_n",
                    choices=["keep_last_n", "keep_best_m", "combined"],
                    help="checkpoint retention policy")
    ap.add_argument("--keep-last-n", type=int, default=3, help="keep last N checkpoints")
    ap.add_argument("--keep-best-m", type=int, default=2, help="keep best M checkpoints")
    ap.add_argument("--metric-for-best", default="eval/loss",
                    help="metric for keep_best_m (lower is better)")
    ap.add_argument("--auto-push", action="store_true",
                    help="push every checkpoint to HF Hub")
    ap.add_argument("--no-push-final", action="store_true",
                    help="don't push final model to HF Hub")
    ap.add_argument("--no-model-card", action="store_true",
                    help="skip model card generation")
    # W&B integration
    ap.add_argument("--no-wandb", action="store_true", help="disable W&B logging")
    ap.add_argument("--wandb-project", default=None, help="override W&B project name")
    ap.add_argument("--wandb-entity", default=None, help="override W&B entity")
    ap.add_argument("--wandb-mode", default="online",
                    choices=["online", "offline", "disabled"],
                    help="W&B mode")
    ap.add_argument("--checkpoint-every", type=int, default=500,
                    help="save checkpoint every N steps")

    args = ap.parse_args()

    torch.manual_seed(args.seed)

    # Load .env if present (for HF/W&B credentials)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass  # python-dotenv not installed, rely on env vars directly

    # Resource guardrail: refuse full-scale launches without a current MEASURED profile.
    ra = load_resource_assumptions()
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "configs", "resource_assumptions.yaml")
    allowed, reason = check_full_run_allowed(ra, args.steps, config_path,
                                             expected_fingerprint={"d_model": args.d_model,
                                                                   "T": args.t_depth,
                                                                   "synthetic": False})
    if not allowed:
        raise SystemExit(f"[guardrail] {reason}")

    go_result = None
    if args.go_no_go_result and os.path.exists(args.go_no_go_result):
        with open(args.go_no_go_result) as f:
            go_result = json.load(f)

    runs = load_condition(args.condition)

    # Build HF/W&B configs that are shared across all runs in this condition
    # Dataset name derived from data file (e.g., gsm8k_train.jsonl -> gsm8k)
    dataset_name = Path(args.data).stem.split('_')[0]

    hf_config = None
    if not args.no_hf:
        # Use first run's run_id for repo naming (Condition E has multiple runs)
        primary_run_id = runs[0]["run_id"]
        hf_config = HFConfig.from_env(
            condition=args.condition,
            dataset=dataset_name,
            run_id=primary_run_id,
            repo_id=args.hf_repo_id,
            retention_policy=args.retention_policy,
            keep_last_n=args.keep_last_n,
            keep_best_m=args.keep_best_m,
            metric_for_best=args.metric_for_best,
            auto_push=args.auto_push,
            push_final=not args.no_push_final,
            generate_model_card=not args.no_model_card,
        )

    wandb_config = None
    if not args.no_wandb:
        primary_run_id = runs[0]["run_id"]
        wandb_config = WandbConfig.from_env(
            condition=args.condition,
            dataset=dataset_name,
            run_id=primary_run_id,
            project=args.wandb_project,
            entity=args.wandb_entity,
            mode=args.wandb_mode,
        )

    summaries = []
    for run in runs:
        # Pass HF/W&B configs to train_run
        summaries.append(train_run(run, args, hf_config, wandb_config, go_result))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
