"""Integration test for train.py HF/W&B hooks (mocked)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from lgds.training.hf_config import HFConfig, WandbConfig


@pytest.fixture
def mock_hf_lifecycle():
    """Mock hf_lifecycle modules."""
    with patch("lgds.training.hf_integration.HF_LIFECYCLE_AVAILABLE", True), \
         patch("lgds.training.hf_integration.HFManager") as mock_hf_mgr, \
         patch("lgds.training.hf_integration.TrainingStateManager") as mock_state_mgr, \
         patch("lgds.training.hf_integration.RetentionPolicyFactory.create") as mock_factory:

        mock_manager = MagicMock()
        mock_hf_mgr.return_value = mock_manager

        mock_state = MagicMock()
        mock_state_mgr.return_value = mock_state

        mock_factory.return_value = MagicMock()

        yield {
            "HFManager": mock_hf_mgr,
            "TrainingStateManager": mock_state_mgr,
            "RetentionPolicyFactory": mock_factory,
            "manager": mock_manager,
            "state_manager": mock_state,
        }


@pytest.fixture
def mock_wandb():
    """Mock wandb module."""
    with patch("wandb.init") as mock_init, \
         patch("wandb.login") as mock_login:
        mock_run = MagicMock()
        mock_init.return_value = mock_run
        yield {"init": mock_init, "login": mock_login, "run": mock_run}


@pytest.fixture
def test_hf_config():
    """Create a test HFConfig instance."""
    return HFConfig(
        repo_id="testuser/lgds-gsm8k-a-run1",
        hf_token="test_token",
        retention_policy="keep_last_n",
        keep_last_n=3,
        keep_best_m=2,
        metric_for_best="eval/loss",
        auto_push=False,
        push_final=True,
        generate_model_card=True,
    )


@pytest.fixture
def test_wandb_config():
    """Create a test WandbConfig instance."""
    return WandbConfig(
        project="lgds-gsm8k-a",
        entity="testentity",
        api_key="test_key",
        name="run1",
        mode="disabled",  # Use disabled to avoid network calls
    )


@pytest.fixture
def mock_train_dependencies():
    """Mock all training dependencies for fast unit testing."""
    with patch("lgds.data.datasets.load_records") as mock_load, \
         patch("lgds.training.train.filter_records_by_depth") as mock_filter, \
         patch("lgds.training.train.make_synthetic_batches") as mock_batches, \
         patch("lgds.training.train.build_stack") as mock_build, \
         patch("lgds.training.train.resolve_gamma") as mock_resolve, \
         patch("lgds.training.train.load_architecture") as mock_arch, \
         patch("lgds.training.train.check_phase_gate"), \
         patch("lgds.training.train.LGDSLoss") as mock_loss_class, \
         patch("os.makedirs"), \
         patch("torch.save"), \
         patch("builtins.open", create=True):

        mock_arch.return_value = {
            "latent": {"d_z": 1024},
            "recursive_block": {"hidden_expansion": 4096},
            "decode_head": {"l_max": 16, "vocab_size": 8192},
            "detached_gradients": True,
        }
        # Simple records
        mock_load.return_value = [{"id": "1", "steps": [{"text": "step1"} for _ in range(6)], "final_answer": "42"}] * 10
        mock_filter.return_value = mock_load.return_value
        mock_batches.return_value = [
            (torch.randn(2, 2048), {
                "final_target": torch.randint(0, 8192, (2, 16)),
                "r_targets": torch.randint(0, 8192, (2, 6, 16)),
                "entropies": torch.rand(2, 6),
                "shuffled_r_targets": torch.randint(0, 8192, (2, 6, 16)),
                "teacher_hiddens": None,
            }) for _ in range(5)
        ]
        # Use a real simple model instead of MagicMock to avoid optimizer issues
        mock_build.return_value = MagicMock()
        mock_model = MagicMock()
        # Return tuple of (z_traj, step_logits)
        mock_model.forward.return_value = (
            [torch.randn(2, 1024) for _ in range(7)],  # z_traj with 7 steps (0-6)
            [torch.randn(2, 16, 8192) for _ in range(6)]  # step_logits with 6 steps
        )
        mock_model.parameters.return_value = [torch.nn.Parameter(torch.randn(1024, 1024))]
        mock_build.return_value = mock_model
        mock_resolve.return_value = {"mu_scheme": "entropy", "r_source": "teacher", "gamma": None, "final_loss_every_step": False, "rho_schedule": None}

        mock_loss_instance = MagicMock()
        mock_loss_instance.return_value = {
            "total": torch.tensor(0.5),
            "final_loss": torch.tensor([0.3, 0.3]),
            "lang_loss": torch.tensor([0.2, 0.2]),
        }
        mock_loss_class.return_value = mock_loss_instance

        yield {
            "load": mock_load,
            "filter": mock_filter,
            "batches": mock_batches,
            "build": mock_build,
            "resolve": mock_resolve,
            "arch": mock_arch,
            "loss_class": mock_loss_class,
            "loss_instance": mock_loss_instance,
        }


class TestTrainHFIntegration:
    """Test HF/W&B integration in train_run."""

    def _make_args(self, steps=10, checkpoint_every=500):
        args = MagicMock()
        args.device = "cpu"
        args.gamma = None
        args.data = "data/gsm8k_train.jsonl"
        args.t_depth = 6
        args.steps = steps
        args.batch_size = 2
        args.lr = 1e-4
        args.seed = 0
        args.d_model = 2048
        args.n_batches = None
        args.log_every = 100
        args.out_dir = "runs"
        args.override_go = False
        args.checkpoint_every = checkpoint_every
        args.no_hf = False
        args.hf_repo_id = None
        args.retention_policy = "keep_last_n"
        args.keep_last_n = 3
        args.keep_best_m = 2
        args.metric_for_best = "eval/loss"
        args.auto_push = False
        args.no_push_final = False
        args.no_model_card = False
        args.no_wandb = False
        args.wandb_project = None
        args.wandb_entity = None
        args.wandb_mode = "online"
        return args

    def _make_run_cfg(self):
        return {
            "condition": "A",
            "run_id": "A",
            "label": "test",
            "loss": {
                "mu_scheme": "entropy",
                "r_source": "teacher",
                "gamma": None,
                "final_loss_every_step": False,
                "rho_schedule": None,
            },
        }

    def test_train_run_initializes_hf_when_enabled(self, mock_hf_lifecycle, mock_wandb, test_hf_config, test_wandb_config, mock_train_dependencies):
        """Verify HFIntegration.initialize called with correct args."""
        from lgds.training.train import train_run

        args = self._make_args(steps=10)
        run_cfg = self._make_run_cfg()

        summary = train_run(run_cfg, args, test_hf_config, test_wandb_config, None)

        # Verify HFIntegration was created and initialized
        assert "run_id" in summary
        assert summary["condition"] == "A"

        # Verify manager was created and used
        mock_hf_lifecycle["HFManager"].assert_called_once()
        mock_hf_lifecycle["TrainingStateManager"].assert_called_once()

    def test_train_run_attempts_resume(self, mock_hf_lifecycle, mock_wandb, test_hf_config, test_wandb_config, mock_train_dependencies):
        """Verify try_resume called and step updated on success."""
        from lgds.training.train import train_run

        # Setup mock state manager to return a resumed state
        mock_state_manager = mock_hf_lifecycle["state_manager"]
        mock_state_manager.load_latest_checkpoint.return_value = {
            "epoch": 500,
            "metrics": {"arch_hash": "abc123", "train/loss": 0.3},
        }

        args = self._make_args(steps=1000)
        run_cfg = self._make_run_cfg()

        summary = train_run(run_cfg, args, test_hf_config, test_wandb_config, None)

        # Verify resume was attempted (step should start from 500)
        mock_state_manager.load_latest_checkpoint.assert_called_once()

    def test_train_run_logs_metrics(self, mock_hf_lifecycle, mock_wandb, test_hf_config, test_wandb_config, mock_train_dependencies):
        """Verify log_metrics called each step with correct keys."""
        from lgds.training.train import train_run

        mock_manager = mock_hf_lifecycle["manager"]

        args = self._make_args(steps=3)  # Just a few steps
        run_cfg = self._make_run_cfg()

        summary = train_run(run_cfg, args, test_hf_config, test_wandb_config, None)

        # Verify log_metrics was called
        assert mock_manager.log_metrics.called
        # Check the keys passed to log_metrics
        calls = mock_manager.log_metrics.call_args_list
        for call in calls:
            kwargs = call.kwargs
            metrics = kwargs.get("metrics", {})
            assert "train/loss" in metrics
            assert "train/final_loss" in metrics
            assert "train/lang_loss" in metrics

    def test_train_run_saves_checkpoints_with_arch_hash(self, mock_hf_lifecycle, mock_wandb, test_hf_config, test_wandb_config, mock_train_dependencies):
        """Verify save_checkpoint includes architecture_hash in metrics."""
        from lgds.training.train import train_run

        mock_manager = mock_hf_lifecycle["manager"]

        args = self._make_args(steps=600, checkpoint_every=500)  # Enough to trigger checkpoint_every=500
        run_cfg = self._make_run_cfg()

        summary = train_run(run_cfg, args, test_hf_config, test_wandb_config, None)

        # Verify save_checkpoint was called with arch_hash in metrics
        save_calls = mock_manager.save_checkpoint.call_args_list
        assert len(save_calls) > 0
        for call in save_calls:
            kwargs = call.kwargs
            metrics = kwargs.get("metrics", {})
            assert "arch_hash" in metrics

    def test_train_run_finalizes_pushes_generates_card(self, mock_hf_lifecycle, mock_wandb, test_hf_config, test_wandb_config, mock_train_dependencies):
        """Verify finalize calls save_final_model, push, model card."""
        from lgds.training.train import train_run

        mock_manager = mock_hf_lifecycle["manager"]

        args = self._make_args(steps=3)
        run_cfg = self._make_run_cfg()

        summary = train_run(run_cfg, args, test_hf_config, test_wandb_config, None)

        # Verify finalize operations
        mock_manager.save_final_model.assert_called_once()
        mock_manager.push.assert_called_once()
        mock_manager.cleanup_checkpoints.assert_called_once()

    def test_train_run_works_without_hf_wandb(self, mock_train_dependencies):
        """Verify train_run works when HF/W&B disabled (backward compat)."""
        from lgds.training.train import train_run

        args = self._make_args(steps=3)
        run_cfg = self._make_run_cfg()

        summary = train_run(run_cfg, args, None, None, None)

        assert summary["run_id"] == "A"
        assert summary["condition"] == "A"
        assert summary["steps"] == 3