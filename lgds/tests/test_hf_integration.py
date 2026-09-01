"""Test HF integration: architecture hash, config building, checkpoint compat."""
from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from lgds.training.architecture_hash import compute_architecture_hash, verify_checkpoint_compatibility
from lgds.training.hf_config import HFConfig, WandbConfig


def test_architecture_hash_deterministic():
    h1 = compute_architecture_hash("A", 2048)
    h2 = compute_architecture_hash("A", 2048)
    assert h1 == h2
    assert len(h1) == 16  # sha256 truncated to 16 chars


def test_architecture_hash_changes_with_d_model():
    h1 = compute_architecture_hash("A", 2048)
    h2 = compute_architecture_hash("A", 1024)  # different d_model
    assert h1 != h2


def test_architecture_hash_changes_with_condition():
    h1 = compute_architecture_hash("A", 2048)
    h3 = compute_architecture_hash("C", 2048)  # different condition
    assert h1 != h3


def test_checkpoint_compat_verification_match():
    hash_val = "abcdef1234567890"
    ok, msg = verify_checkpoint_compatibility(hash_val, hash_val)
    assert ok
    assert "matches" in msg.lower()


def test_checkpoint_compat_verification_mismatch():
    ok, msg = verify_checkpoint_compatibility("different_hash_1234", "expected_hash_5678")
    assert not ok
    assert "mismatch" in msg.lower()


def test_checkpoint_compat_verification_missing():
    ok, msg = verify_checkpoint_compatibility("", "expected_hash_5678")
    assert not ok
    assert "missing" in msg.lower()


def test_hf_config_from_env(monkeypatch):
    monkeypatch.setenv("HF_USERNAME", "testuser")
    cfg = HFConfig.from_env("A", "gsm8k", "run1")
    assert cfg.repo_id == "testuser/lgds-gsm8k-a-run1"
    assert cfg.retention_policy == "keep_last_n"
    assert cfg.keep_last_n == 3


def test_hf_config_from_env_with_repo_id(monkeypatch):
    monkeypatch.setenv("HF_USERNAME", "testuser")
    monkeypatch.setenv("HF_REPO_ID", "customuser/custom-repo")
    cfg = HFConfig.from_env("A", "gsm8k", "run1")
    assert cfg.repo_id == "customuser/custom-repo"


def test_wandb_config_from_env(monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "testentity")
    cfg = WandbConfig.from_env("A", "gsm8k", "run1")
    assert cfg.project == "lgds-gsm8k-a"
    assert cfg.entity == "testentity"
    assert cfg.name == "run1"
    assert cfg.reinit == "create_new"


def test_wandb_config_from_env_with_project(monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "testentity")
    monkeypatch.setenv("WANDB_PROJECT", "custom-project")
    cfg = WandbConfig.from_env("A", "gsm8k", "run1")
    assert cfg.project == "custom-project"


def test_hf_config_overrides(monkeypatch):
    monkeypatch.setenv("HF_USERNAME", "testuser")
    cfg = HFConfig.from_env("A", "gsm8k", "run1",
                            retention_policy="keep_best_m",
                            keep_best_m=5,
                            auto_push=True)
    assert cfg.retention_policy == "keep_best_m"
    assert cfg.keep_best_m == 5
    assert cfg.auto_push is True


def test_wandb_config_overrides(monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "testentity")
    cfg = WandbConfig.from_env("A", "gsm8k", "run1",
                               project="custom-proj",
                               mode="offline",
                               tags=["test", "smoke"])
    assert cfg.project == "custom-proj"
    assert cfg.mode == "offline"
    assert cfg.tags == ["test", "smoke"]


class TestHFIntegration:
    """Tests for HFIntegration class (mocked hf_lifecycle)."""

    @patch("lgds.training.hf_integration.HF_LIFECYCLE_AVAILABLE", True)
    @patch("lgds.training.hf_integration.HFManager")
    @patch("lgds.training.hf_integration.TrainingStateManager")
    @patch("lgds.training.hf_integration.RetentionPolicyFactory.create")
    def test_initialize_creates_managers(self, mock_factory, mock_state_mgr, mock_hf_mgr):
        from lgds.training.hf_integration import HFIntegration
        import torch.nn as nn

        hf_config = HFConfig(repo_id="test/model", hf_token="test_token")
        wandb_config = WandbConfig(mode="disabled")

        integration = HFIntegration(hf_config, wandb_config)
        model = nn.Linear(10, 10)

        config_dict = {"test": "config"}
        integration.initialize("A", 2048, config_dict, model)

        assert integration.enabled
        assert integration.arch_hash  # hash computed
        mock_hf_mgr.assert_called_once()
        mock_state_mgr.assert_called_once()
        mock_factory.assert_called_once()

    @patch("lgds.training.hf_integration.HF_LIFECYCLE_AVAILABLE", False)
    def test_init_without_hf_lifecycle(self):
        from lgds.training.hf_integration import HFIntegration
        import torch.nn as nn

        hf_config = HFConfig(repo_id="test/model")
        integration = HFIntegration(hf_config, None)
        model = nn.Linear(10, 10)

        # Should not raise, just disable
        integration.initialize("A", 2048, {}, model)
        assert not integration.enabled

    @patch("lgds.training.hf_integration.HF_LIFECYCLE_AVAILABLE", True)
    @patch("lgds.training.hf_integration.HFManager")
    @patch("lgds.training.hf_integration.TrainingStateManager")
    @patch("lgds.training.hf_integration.RetentionPolicyFactory.create")
    def test_log_metrics_calls_both(self, mock_factory, mock_state_mgr, mock_hf_mgr):
        from lgds.training.hf_integration import HFIntegration
        import torch.nn as nn

        hf_config = HFConfig(repo_id="test/model")
        wandb_config = WandbConfig(mode="disabled")

        integration = HFIntegration(hf_config, wandb_config)
        model = nn.Linear(10, 10)
        integration.initialize("A", 2048, {}, model)

        integration.log_metrics({"loss": 0.5}, step=10)

        integration._manager.log_metrics.assert_called_once_with({"loss": 0.5}, step=10)

    @patch("lgds.training.hf_integration.HF_LIFECYCLE_AVAILABLE", True)
    @patch("lgds.training.hf_integration.HFManager")
    @patch("lgds.training.hf_integration.TrainingStateManager")
    @patch("lgds.training.hf_integration.RetentionPolicyFactory.create")
    def test_save_checkpoint_includes_arch_hash(self, mock_factory, mock_state_mgr, mock_hf_mgr):
        from lgds.training.hf_integration import HFIntegration
        import torch.nn as nn
        import torch.optim as optim

        hf_config = HFConfig(repo_id="test/model")
        integration = HFIntegration(hf_config, None)
        model = nn.Linear(10, 10)
        optimizer = optim.Adam(model.parameters())
        integration.initialize("A", 2048, {}, model)

        integration.save_checkpoint(model, optimizer, 100, {"loss": 0.5}, {})

        # Verify arch_hash was added to metrics
        call_args = integration._manager.save_checkpoint.call_args
        assert call_args is not None
        metrics_arg = call_args.kwargs.get("metrics", {})
        assert "arch_hash" in metrics_arg
        assert metrics_arg["arch_hash"] == integration.arch_hash