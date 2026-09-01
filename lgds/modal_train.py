"""Modal.com GPU training integration for LGDS."""
from __future__ import annotations

import os
import modal
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModalConfig:
    """Modal.com configuration for GPU training."""

    # Modal app name
    app_name: str = "lgds-training"

    # GPU type: "A100", "H100", "A10G", "T4"
    gpu_type: str = "A100"

    # Number of GPUs
    gpu_count: int = 1

    # Memory per GPU (GB)
    gpu_memory: int = 40

    # Timeout in seconds
    timeout: int = 3600 * 12  # 12 hours

    # Volumes for persistence
    volume_name: str = "lgds-checkpoints"
    volume_mount_path: str = "/vol/checkpoints"

    # HF token secret name in Modal
    hf_token_secret: str = "hf-token"

    # W&B API key secret name in Modal
    wandb_api_key_secret: str = "wandb-api-key"

    # W&B entity secret name in Modal
    wandb_entity_secret: str = "wandb-entity"

    # Python version
    python_version: str = "3.11"

    # Base image (prebuilt with torch, transformers, etc.)
    base_image: str = "pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime"

    # Additional pip packages
    extra_pip_packages: list[str] = None

    def __post_init__(self):
        if self.extra_pip_packages is None:
            self.extra_pip_packages = [
                "huggingface-lifecycle @ git+https://github.com/codewithdark-git/huggingface-lifecycle.git",
                "wandb>=0.17",
                "python-dotenv>=1.0",
                "pyyaml>=6.0",
                "safetensors",
            ]


config = ModalConfig()
app = modal.App(config.app_name)

# Create Modal image with all dependencies
image = (
    modal.Image.from_registry(config.base_image, add_python=config.python_version)
    .apt_install("git")
    .pip_install(
        "torch>=2.5",
        "transformers @ git+https://github.com/huggingface/transformers.git",
        "datasets>=3.0",
        "numpy",
        "accelerate",
        *config.extra_pip_packages,
    )
)

# Create volume for checkpoints
volume = modal.Volume.from_name(config.volume_name, create_if_missing=True)


@app.function(
    image=image,
    gpu=f"{config.gpu_type}:{config.gpu_count}",
    timeout=config.timeout,
    volumes={config.volume_mount_path: volume},
    secrets=[
        modal.Secret.from_name(config.hf_token_secret),
        modal.Secret.from_name(config.wandb_api_key_secret),
        modal.Secret.from_name(config.wandb_entity_secret),
    ],
)
def train_modal(*args):
    """Run LGDS training on Modal GPU.

    All arguments are passed through to `python -m lgds.training.train`.
    Use as: train_modal.remote("--condition", "A", "--data", "/path", "--steps", "10000", ...)
    """
    import subprocess

    # Set environment variables from Modal secrets
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    os.environ["WANDB_API_KEY"] = os.environ.get("WANDB_API_KEY", "")
    os.environ["WANDB_ENTITY"] = os.environ.get("WANDB_ENTITY", "")

    # Build command - pass all args directly to train.py
    cmd = ["python", "-m", "lgds.training.train"] + list(args)

    # Run training
    print(f"[modal] Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd="/root")

    # Commit volume changes
    volume.commit()

    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


# CLI entrypoint for modal deployment
if __name__ == "__main__":
    import sys

    with modal.enable_output():
        if len(sys.argv) < 2:
            print("Usage: python -m lgds.modal_train deploy")
            print("       python -m lgds.modal_train run --condition A --data /path --steps 10000 ...")
            print("       (All train.py arguments are passed through)")
            sys.exit(1)

        if sys.argv[1] == "deploy":
            print(f"Deploying Modal app: {config.app_name}")
            # Deployment happens when importing this module with modal run/modal deploy
        elif sys.argv[1] == "run":
            # Check if modal is running (deployed app)
            print("To run training on Modal, use:")
            print(f"  modal run lgds.modal_train::train_modal {' '.join(sys.argv[2:])}")
            print("")
            print("Or deploy first, then run:")
            print(f"  modal deploy lgds.modal_train")
            print(f"  modal run lgds.modal_train::train_modal {' '.join(sys.argv[2:])}")
        else:
            print(f"Unknown command: {sys.argv[1]}")
            sys.exit(1)