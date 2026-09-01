# Model Training on Modal.com

This directory contains Modal.com configuration for running LGDS training on GPU.

## Prerequisites

1. **Install Modal CLI:**
   ```bash
   pip install modal
   modal setup  # Authenticate with your Modal account
   ```

2. **Create Modal Secrets** (run once):
   ```bash
   # HF Token (for pushing to Hub)
   modal secret create hf-token HF_TOKEN=your_hf_token

   # W&B API Key
   modal secret create wandb-api-key WANDB_API_KEY=your_wandb_key

   # W&B Entity (optional, for team workspaces)
   modal secret create wandb-entity WANDB_ENTITY=your_entity
   ```

3. **Create Persistent Volume:**
   ```bash
   modal volume create lgds-checkpoints
   ```

## Quick Start

### Deploy the Modal App
```bash
python -m lgds.modal_train deploy
```

### Run Training on Modal GPU
All arguments are passed through directly to `train.py` - use any argument that `train.py` accepts.

```bash
# Basic run (Condition A, 10k steps on A100)
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 10000 \
  --batch-size 16 \
  --gpu-type A100

# With HF Hub push and W&B logging
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 50000 \
  --batch-size 16 \
  --lr 1e-4 \
  --gamma 0.5 \
  --wandb-project lgds-gsm8k-A \
  --hf-repo-id youruser/lgds-gsm8k-A-run1 \
  --auto-push \
  --checkpoint-every 500 \
  --retention-policy combined \
  --keep-last-n 3 \
  --keep-best-m 2

# Run Phase 2 Condition (requires go/no-go PASS or override)
modal run lgds.modal_train::train_modal \
  --condition B \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 50000 \
  --override-go \
  --wandb-project lgds-gsm8k-B \
  --hf-repo-id youruser/lgds-gsm8k-B-run1

# Smoke test (synthetic, CPU-like on GPU)
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 100 \
  --batch-size 2 \
  --n-batches 5

# T-depth sweep
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 10000 \
  --t-depth 4

# Custom learning rate and seed
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 10000 \
  --lr 3e-4 \
  --seed 42

# Disable HF/W&B (local-only)
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 10000 \
  --no-hf \
  --no-wandb
```

### Using the Local CLI Wrapper
```bash
# Deploy
python -m lgds.modal_train deploy

# Run (forwards all args to train_modal.remote)
python -m lgds.modal_train run --condition A --data /vol/checkpoints/data/gsm8k_train.jsonl --steps 10000
```

## Data Preparation

Upload training data to Modal volume:
```bash
# Local to Modal volume
modal volume put lgds-checkpoints data/processed/gsm8k_train.jsonl /data/gsm8k_train.jsonl

# Or download directly in Modal (see modal_data_prep.py)
modal run lgds.modal_data_prep::prepare_gsm8k_data
modal run lgds.modal_data_prep::prepare_math_data
modal run lgds.modal_data_prep::generate_teacher_traces --data_path /vol/checkpoints/data/gsm8k_train.jsonl --output_path /vol/checkpoints/data/gsm8k_enriched.jsonl
modal run lgds.modal_data_prep::build_vocab --data_path /vol/checkpoints/data/gsm8k_enriched.jsonl --vocab_output /vol/checkpoints/data/vocab.json
modal run lgds.modal_data_prep::encode_records --data_path /vol/checkpoints/data/gsm8k_enriched.jsonl --vocab_path /vol/checkpoints/data/vocab.json --output_path /vol/checkpoints/data/gsm8k_encoded.jsonl
```

### List data in volume
```bash
modal run lgds.modal_data_prep::list_data
```

## All train.py Arguments (passed through dynamically)

| Argument | Description | Default |
|----------|-------------|---------|
| `--condition` | A, Aprime, B, C, Cprime, D, E | required |
| `--gamma` | entropy-temperature sweep parameter | None |
| `--data` | processed records .jsonl | required |
| `--t-depth` | fixed recursion depth T (1..8) | 6 |
| `--steps` | training steps | 1000 |
| `--batch-size` | batch size | 8 |
| `--lr` | learning rate | 1e-4 |
| `--seed` | random seed | 0 |
| `--d-model` | model dimension | 2048 |
| `--n-batches` | cap synthetic batches | steps/batch_size |
| `--log-every` | log interval | 100 |
| `--out-dir` | output directory | runs |
| `--device` | device (cuda/cpu) | cuda |
| `--override-go` | force Phase 2 without go/no-go | false |
| `--go-no-go-result` | path to go/no-go result json | None |
| `--no-hf` | disable HF Hub integration | false |
| `--hf-repo-id` | HF repo ID (auto from env) | None |
| `--retention-policy` | keep_last_n, keep_best_m, combined | keep_last_n |
| `--keep-last-n` | keep last N checkpoints | 3 |
| `--keep-best-m` | keep best M checkpoints | 2 |
| `--metric-for-best` | metric for best (lower better) | eval/loss |
| `--auto-push` | push every checkpoint to HF Hub | false |
| `--no-push-final` | don't push final model | false |
| `--no-model-card` | skip model card generation | false |
| `--no-wandb` | disable W&B logging | false |
| `--wandb-project` | W&B project name | auto |
| `--wandb-entity` | W&B entity | auto |
| `--wandb-mode` | online, offline, disabled | online |
| `--checkpoint-every` | checkpoint interval | 500 |

## Modal Configuration Options

These are set in `ModalConfig` class in `modal_train.py`:

| Option | Description | Default |
|--------|-------------|---------|
| `gpu_type` | GPU type (A100, H100, A10G, T4) | A100 |
| `gpu_count` | Number of GPUs | 1 |
| `timeout` | Max runtime (seconds) | 43200 (12h) |
| `volume_name` | Persistent volume name | lgds-checkpoints |
| `volume_mount_path` | Volume mount path | /vol/checkpoints |

To customize, edit `ModalConfig` in `lgds/modal_train.py` or create a custom config.

## Monitoring

- **W&B Dashboard:** https://wandb.ai/your-entity/lgds-gsm8k-A
- **HF Hub Model:** https://huggingface.co/youruser/lgds-gsm8k-A-run1
- **Modal Logs:** `modal run logs <function-call-id>`

## Cost Estimation (A100 40GB)

| Steps | Batch Size | Est. Time | Est. Cost |
|-------|------------|-----------|-----------|
| 10,000 | 16 | ~30 min | ~$1.50 |
| 50,000 | 16 | ~2.5 hrs | ~$12.50 |
| 100,000 | 16 | ~5 hrs | ~$25.00 |

*Prices based on Modal A100 40GB at ~$2.50/hr*

## Troubleshooting

### Check Secrets
```bash
modal secret list
```

### Check Volume
```bash
modal volume list lgds-checkpoints
```

### Debug Training
```bash
# Run with shorter steps for testing
modal run lgds.modal_train::train_modal \
  --condition A \
  --data /vol/checkpoints/data/gsm8k_train.jsonl \
  --steps 100 \
  --batch-size 2
```

### View Logs
```bash
modal run logs <call-id>
```

### Common Issues

1. **HF Token not found**: Ensure `modal secret create hf-token HF_TOKEN=...` was run
2. **W&B not logging**: Check `wandb-api-key` and `wandb-entity` secrets
3. **Volume not found**: Run `modal volume create lgds-checkpoints`
4. **Data not found**: Upload data with `modal volume put` or run data prep functions
5. **Import errors**: The Modal image installs from GitHub - check network access