"""HF Hub integration wrapper around hf_lifecycle.HFManager."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional
import torch

from .hf_config import HFConfig, WandbConfig
from lgds.training.architecture_hash import compute_architecture_hash, verify_checkpoint_compatibility

# Optional imports - gracefully handle missing hf_lifecycle
try:
    from hf_lifecycle import HFManager, KeepLastN, KeepBestM, CombinedRetentionPolicy
    from hf_lifecycle import TrainingStateManager
    HF_LIFECYCLE_AVAILABLE = True
except ImportError:
    HF_LIFECYCLE_AVAILABLE = False
    HFManager = None  # type: ignore
    KeepLastN = None  # type: ignore
    KeepBestM = None  # type: ignore
    CombinedRetentionPolicy = None  # type: ignore
    TrainingStateManager = None  # type: ignore


class RetentionPolicyFactory:
    """Factory for creating retention policy instances."""

    @staticmethod
    def create(
        policy: str,
        keep_last_n: int = 3,
        keep_best_m: int = 2,
        metric: str = "eval/loss",
    ):
        """Create retention policy from string name."""
        if not HF_LIFECYCLE_AVAILABLE:
            raise ImportError(
                "hf_lifecycle not installed. Run: "
                "pip install git+https://github.com/codewithdark-git/huggingface-lifecycle.git"
            )

        if policy == "keep_last_n":
            return KeepLastN(keep_last_n)
        elif policy == "keep_best_m":
            return KeepBestM(keep_best_m, metric=metric, mode="min")
        elif policy == "combined":
            return CombinedRetentionPolicy([
                KeepLastN(keep_last_n),
                KeepBestM(keep_best_m, metric=metric, mode="min"),
            ])
        raise ValueError(
            f"Unknown retention policy: {policy}. "
            f"Choose from: keep_last_n, keep_best_m, combined"
        )


class HFIntegration:
    """Wraps HFManager + TrainingStateManager for LGDS training loop.

    Provides:
    - Architecture hash computation and compatibility checking
    - Checkpoint saving with retention policies
    - Auto-resume from latest compatible checkpoint
    - Metrics logging to HF Hub and W&B
    - Final model saving and model card generation
    - Batch push to Hub with cleanup
    """

    def __init__(
        self,
        hf_config: Optional[HFConfig] = None,
        wandb_config: Optional[WandbConfig] = None,
    ):
        """Initialize integration wrapper.

        Args:
            hf_config: HF Hub configuration (None disables HF integration)
            wandb_config: W&B configuration (None disables W&B integration)
        """
        self.hf_config = hf_config
        self.wandb_config = wandb_config
        self._manager: Optional[HFManager] = None
        self._state_manager: Optional[TrainingStateManager] = None
        self._wandb_run = None
        self.arch_hash = ""
        self._enabled = hf_config is not None and HF_LIFECYCLE_AVAILABLE

    @property
    def enabled(self) -> bool:
        """Return True if HF integration is active."""
        return self._enabled

    def initialize(
        self,
        condition: str,
        d_model: int,
        config_dict: dict[str, Any],
        model: torch.nn.Module,
    ) -> None:
        """Initialize HFManager, TrainingStateManager, W&B, and compute architecture hash.

        Args:
            condition: Ablation condition name
            d_model: Backbone model dimension
            config_dict: Full training configuration for hyperparameter tracking
            model: The LGDSStack model (for architecture registration)
        """
        if not self._enabled:
            return

        # Compute architecture hash for compatibility checking
        self.arch_hash = compute_architecture_hash(condition, d_model)

        # Create retention policy
        retention = RetentionPolicyFactory.create(
            self.hf_config.retention_policy,
            self.hf_config.keep_last_n,
            self.hf_config.keep_best_m,
            self.hf_config.metric_for_best,
        )

        # Initialize HFManager
        self._manager = HFManager(
            repo_id=self.hf_config.repo_id,
            local_dir=self.hf_config.local_dir,
            checkpoint_dir=self.hf_config.checkpoint_dir,
            hf_token=self.hf_config.hf_token,
            private=self.hf_config.private,
            retention_policy=retention,
            auto_push=self.hf_config.auto_push,
            model=model,  # for architecture registration with AutoClasses
        )

        # Initialize TrainingStateManager for auto-resume + compat check
        self._state_manager = TrainingStateManager(
            checkpoint_dir=Path(self.hf_config.local_dir) / self.hf_config.checkpoint_dir,
            compatibility_check_fn=lambda ckpt: verify_checkpoint_compatibility(
                ckpt.get("arch_hash", ""), self.arch_hash
            ),
        )

        # Initialize W&B
        if self.wandb_config and self.wandb_config.mode != "disabled":
            self._init_wandb(config_dict)

        # Track hyperparameters in HF
        self._manager.track_hyperparameters(config_dict)
        self._manager.track_hyperparameters({"architecture_hash": self.arch_hash})

    def _init_wandb(self, config_dict: dict[str, Any]) -> None:
        """Initialize W&B run."""
        import wandb

        # Login if API key provided
        if self.wandb_config.api_key:
            wandb.login(key=self.wandb_config.api_key, relogin=True)

        self._wandb_run = wandb.init(
            project=self.wandb_config.project,
            entity=self.wandb_config.entity,
            name=self.wandb_config.name,
            tags=self.wandb_config.tags,
            config=config_dict,
            reinit=self.wandb_config.reinit,
            mode=self.wandb_config.mode,
        )

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        """Log metrics to both HF Hub and W&B.

        Args:
            metrics: Dictionary of metric name -> value
            step: Training step/epoch
        """
        if not self._enabled:
            return

        if self._manager:
            self._manager.log_metrics(metrics, step=step)

        if self._wandb_run:
            self._wandb_run.log(metrics, step=step)

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        metrics: dict[str, float],
        config: dict[str, Any],
        is_best: bool = False,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ) -> None:
        """Save checkpoint with architecture hash, optionally push to Hub.

        Args:
            model: Model to checkpoint
            optimizer: Optimizer state
            step: Current training step
            metrics: Current metrics dict
            config: Full configuration dict
            is_best: Whether this is the best checkpoint so far
            scheduler: Optional learning rate scheduler
        """
        if not self._enabled or not self._manager:
            return

        # Include architecture hash in checkpoint metadata
        ckpt_metrics = {**metrics, "arch_hash": self.arch_hash}

        self._manager.save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=step,  # hf_lifecycle uses epoch; we map step -> epoch
            metrics=ckpt_metrics,
            config=config,
            push=self.hf_config.auto_push or is_best,
            scheduler=scheduler,
        )

    def try_resume(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ) -> tuple[bool, int, dict[str, Any]]:
        """Attempt auto-resume from latest compatible checkpoint.

        The TrainingStateManager will:
        1. Find the latest checkpoint
        2. Verify architecture_hash matches current config
        3. Load model/optimizer/scheduler state
        4. Return the step and metrics

        Args:
            model: Model to load state into
            optimizer: Optimizer to load state into
            scheduler: Optional scheduler to load state into

        Returns:
            (resumed, step, metrics) - resumed=True if successful
        """
        if not self._enabled or not self._state_manager:
            return False, 0, {}

        state = self._state_manager.load_latest_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )

        if state is None:
            return False, 0, {}

        step = state.get("epoch", 0)
        metrics = state.get("metrics", {})
        return True, step, metrics

    def finalize(self, model: torch.nn.Module, config: dict[str, Any]) -> None:
        """Save final model, generate model card, push to Hub, cleanup.

        Args:
            model: Trained model
            config: Full configuration dict
        """
        if not self._enabled or not self._manager:
            return

        # Save final model in safetensors format
        self._manager.save_final_model(
            model=model,
            format="safetensors",
            config={**config, "architecture_hash": self.arch_hash},
        )

        # Generate and save model card
        if self.hf_config.generate_model_card:
            self._generate_model_card(model, config)

        # Batch push all artifacts to Hub
        self._manager.push(
            push_checkpoints=True,
            push_metadata=True,
            push_final_model=self.hf_config.push_final,
        )

        # Cleanup old checkpoints per retention policy
        self._manager.cleanup_checkpoints()

        # Finish W&B run
        if self._wandb_run:
            self._wandb_run.finish()

    def _generate_model_card(self, model: torch.nn.Module, config: dict[str, Any]) -> None:
        """Generate README.md model card from template."""
        if not self._enabled:
            return

        # Use custom template if provided
        if self.hf_config.model_card_template:
            template_path = Path(self.hf_config.model_card_template)
            if template_path.exists():
                template = template_path.read_text()
                card_content = template.format(
                    repo_id=self.hf_config.repo_id,
                    arch_hash=self.arch_hash,
                    config=self._dict_to_yaml(config),
                )
            else:
                card_content = self._default_model_card(config)
        else:
            card_content = self._default_model_card(config)

        # Write to local repo directory
        card_path = Path(self.hf_config.local_dir) / "README.md"
        card_path.write_text(card_content)

    def _default_model_card(self, config: dict[str, Any]) -> str:
        """Generate default model card content."""
        import yaml

        condition = config.get("condition", "unknown").upper()
        dataset = config.get("dataset", "unknown").upper()

        return f"""---
license: mit
tags:
  - lgds
  - recursive-reasoning
  - {condition.lower()}
  - {dataset.lower()}
---

# LGDS {condition} on {dataset}

**Architecture hash:** `{self.arch_hash}`

This model was trained with the LGDS (Step-Synchronized Language Supervision)
framework on the {dataset} dataset using Condition {condition}.

## Configuration

```yaml
{yaml.dump(config, default_flow_style=False, sort_keys=False)}
```

## Architecture

- Latent dimension (d_z): {config.get('architecture', {}).get('latent', {}).get('d_z', '?')}
- Recursive block hidden expansion: {config.get('architecture', {}).get('recursive_block', {}).get('hidden_expansion', '?')}
- Decode head L_max: {config.get('architecture', {}).get('decode_head', {}).get('l_max', '?')}
- Decode head vocab_size: {config.get('architecture', {}).get('decode_head', {}).get('vocab_size', '?')}
- Detached gradients: {config.get('architecture', {}).get('detached_gradients', '?')}

## Training

- Condition: {condition}
- Steps: {config.get('steps', '?')}
- Batch size: {config.get('batch_size', '?')}
- Learning rate: {config.get('lr', '?')}
- Recursion depth (T): {config.get('t_depth', '?')}
- d_model: {config.get('d_model', '?')}
- Device: {config.get('device', '?')}
- Seed: {config.get('seed', '?')}

## Usage

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("{self.hf_config.repo_id}", trust_remote_code=True)
```

## Citation

If you use this model, please cite the LGDS paper.
"""

    def _dict_to_yaml(self, d: dict[str, Any]) -> str:
        """Convert dict to YAML string."""
        import yaml
        return yaml.dump(d, default_flow_style=False, sort_keys=False)

    @contextmanager
    def run_context(self):
        """Context manager for automatic initialization/finalization.

        Usage:
            with hf_integration.run_context():
                train(...)
        """
        try:
            yield self
        finally:
            # Finalization handled by caller via explicit finalize() call
            pass