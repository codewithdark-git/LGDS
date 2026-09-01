"""HF Hub and W&B integration config (single source of truth)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class HFConfig:
    """Hugging Face Hub integration configuration.

    Attributes:
        repo_id: HF repository ID (e.g., "username/lgds-gsm8k-A")
        local_dir: Local mirror root directory
        checkpoint_dir: Subdirectory under local_dir for checkpoints
        hf_token: HF API token (from env if None)
        private: Whether repo should be private
        retention_policy: "keep_last_n" | "keep_best_m" | "combined"
        keep_last_n: Number of recent checkpoints to retain
        keep_best_m: Number of best checkpoints to retain (by metric)
        metric_for_best: Metric name for KeepBestM (lower is better)
        auto_push: Push every checkpoint to Hub if True
        push_final: Push final model to Hub
        generate_model_card: Auto-generate README.md model card
        model_card_template: Path to custom model card template (optional)
    """

    repo_id: str
    local_dir: str = "hf_repos"
    checkpoint_dir: str = "checkpoints"
    hf_token: Optional[str] = None
    private: bool = True
    retention_policy: str = "keep_last_n"
    keep_last_n: int = 3
    keep_best_m: int = 2
    metric_for_best: str = "eval/loss"
    auto_push: bool = False
    push_final: bool = True
    generate_model_card: bool = True
    model_card_template: Optional[str] = None

    @classmethod
    def from_env(
        cls,
        condition: str,
        dataset: str,
        run_id: str,
        **overrides,
    ) -> "HFConfig":
        """Build config from environment variables + overrides.

        Args:
            condition: Ablation condition (A, B, C, etc.)
            dataset: Dataset name (gsm8k, math, etc.)
            run_id: Unique run identifier
            **overrides: Any field overrides (e.g., from CLI args)

        Returns:
            Configured HFConfig instance
        """
        username = os.getenv("HF_USERNAME") or "anonymous"
        repo_id = f"{username}/lgds-{dataset}-{condition.lower()}-{run_id}"

        # Allow repo_id override via env
        env_repo_id = os.getenv("HF_REPO_ID")
        if env_repo_id:
            repo_id = env_repo_id

        # Build base config, then apply overrides
        base_kwargs = {
            "repo_id": repo_id,
            "hf_token": os.getenv("HF_TOKEN"),
        }
        base_kwargs.update(overrides)
        return cls(**base_kwargs)


@dataclass
class WandbConfig:
    """Weights & Biases integration configuration.

    Attributes:
        project: W&B project name (defaults to "lgds-{dataset}-{condition}")
        entity: W&B entity (team/org), from WANDB_ENTITY env
        api_key: W&B API key, from WANDB_API_KEY env
        name: Run name (defaults to run_id)
        tags: List of tags for the run
        reinit: "create_new" | "never" | "finish_previous"
                "create_new" allows sequential runs in same process
        mode: "online" | "offline" | "disabled"
    """

    project: Optional[str] = None
    entity: Optional[str] = None
    api_key: Optional[str] = None
    name: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    reinit: str = "create_new"
    mode: str = "online"

    @classmethod
    def from_env(
        cls,
        condition: str,
        dataset: str,
        run_id: str,
        **overrides,
    ) -> "WandbConfig":
        """Build config from environment variables + overrides."""
        project = f"lgds-{dataset}-{condition.lower()}"

        # Allow project override via env
        env_project = os.getenv("WANDB_PROJECT")
        if env_project:
            project = env_project

        # Build base config, then apply overrides
        base_kwargs = {
            "project": project,
            "entity": os.getenv("WANDB_ENTITY"),
            "api_key": os.getenv("WANDB_API_KEY"),
            "name": run_id,
        }
        base_kwargs.update(overrides)
        return cls(**base_kwargs)