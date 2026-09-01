"""Modal data preparation - download and process datasets on Modal GPU."""
from __future__ import annotations

import modal

# Modal app for data preparation
app = modal.App("lgds-data-prep")

# Image with data processing dependencies
image = (
    modal.Image.from_registry("pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime", add_python="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.5",
        "transformers @ git+https://github.com/huggingface/transformers.git",
        "datasets>=3.0",
        "pyyaml>=6.0",
        "numpy",
        "safetensors",
        "accelerate",
        "bitsandbytes>=0.43",
        "huggingface-lifecycle @ git+https://github.com/codewithdark-git/huggingface-lifecycle.git",
    )
    .add_local_python_source("lgds", copy=True)
)

# Volume for data persistence
volume = modal.Volume.from_name("lgds-checkpoints", create_if_missing=True)

# HF token secret for gated datasets
hf_secret = modal.Secret.from_name("hf-token")


@app.function(
    image=image,
    secrets=[hf_secret],
    volumes={"/vol/checkpoints": volume},
    timeout=3600,
    gpu="T4",  # Light GPU for data prep
)
def prepare_gsm8k_data(output_dir: str = "/vol/checkpoints/data"):
    """Download and prepare GSM8K dataset for LGDS training."""
    import os
    import json
    from datasets import load_dataset

    os.makedirs(output_dir, exist_ok=True)

    print("Downloading GSM8K...")
    ds = load_dataset("openai/gsm8k", "main", split="train")

    records = []
    for i, ex in enumerate(ds):
        records.append({
            "id": f"gsm8k-train-{i}",
            "problem": ex["question"],
            "answer": ex["answer"].strip(),
            "domain": "gsm8k",
            # Placeholder steps - will be filled by teacher generation
            "steps": [],
            "final_answer": ex["answer"].strip(),
        })

    output_path = os.path.join(output_dir, "gsm8k_train.jsonl")
    with open(output_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Saved {len(records)} GSM8K records to {output_path}")
    volume.commit()
    return {"records": len(records), "path": output_path}


@app.function(
    image=image,
    secrets=[hf_secret],
    volumes={"/vol/checkpoints": volume},
    timeout=3600,
    gpu="T4",
)
def prepare_math_data(output_dir: str = "/vol/checkpoints/data"):
    """Download and prepare MATH dataset (requires HF auth for competition_math)."""
    import os
    import json
    from datasets import load_dataset

    os.makedirs(output_dir, exist_ok=True)

    print("Downloading MATH (competition_math)...")
    try:
        ds = load_dataset("competition_math", split="train")
    except Exception as e:
        print(f"MATH requires HF auth. Error: {e}")
        # Fallback to MATH-500
        print("Falling back to HuggingFaceH4/MATH-500...")
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")

    records = []
    for i, ex in enumerate(ds):
        records.append({
            "id": f"math-train-{i}",
            "problem": ex["problem"],
            "answer": ex["solution"].strip(),
            "domain": "math",
            "steps": [],
            "final_answer": ex["solution"].strip(),
        })

    output_path = os.path.join(output_dir, "math_train.jsonl")
    with open(output_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Saved {len(records)} MATH records to {output_path}")
    volume.commit()
    return {"records": len(records), "path": output_path}


@app.function(
    image=image,
    volumes={"/vol/checkpoints": volume},
    secrets=[hf_secret],
    timeout=7200,
    gpu="A100",  # Need GPU for teacher generation
    env={"TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
)
def generate_teacher_traces(
    data_path: str,
    output_path: str,
    model_name: str = "Qwen/Qwen3-1.7B",
    t_depth: int = 6,
    rollouts: int = 8,
    batch_size: int = 4,
):
    """Generate teacher traces using Qwen3-1.7B on Modal GPU."""
    import os
    import json
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from lgds.data.teacher_generate import (
        generate_traces,
        build_records,
        TeacherConfig,
    )
    from lgds.data.verifier_math import check_final_answer as verify_answer

    # Load data
    records = []
    with open(data_path) as f:
        for line in f:
            records.append(json.loads(line))

    # Test with just 3 examples first
    test_records = records[:3]
    print(f"Testing with {len(test_records)} examples...", flush=True)

    # Load model without quantization for faster generation
    print(f"Loading {model_name}...", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("Tokenizer loaded", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print("Model loaded", flush=True)
        model.eval()
        print(f"Model loaded on device: {next(model.parameters()).device}", flush=True)
    except Exception as e:
        print(f"Error loading model: {e}", flush=True)
        raise

    # Configure teacher generation
    config = TeacherConfig(
        n_rollouts=rollouts,
        t_max=t_depth,
        l_max=16,
        max_new_tokens=256,
        temperature=0.8,
        seed=0,
    )
    domain = records[0].get("domain", "gsm8k") if records else "gsm8k"

    # Generate traces for test set first
    print(f"Generating {rollouts} rollouts per step for {len(test_records)} test records...", flush=True)
    try:
        rollouts_dict = generate_traces(
            model=model,
            tokenizer=tokenizer,
            examples=test_records,
            config=config,
            domain=domain,
            batch_size=1,  # Use batch_size=1 to avoid OOM
        )
        print(f"Test generation complete: {len(rollouts_dict)} examples with rollouts", flush=True)
        for ex_id, ro_list in rollouts_dict.items():
            print(f"  {ex_id}: {len(ro_list)} valid rollouts", flush=True)
            for i, ro in enumerate(ro_list):
                print(f"    Rollout {i}: {len(ro.steps)} steps, final='{ro.final_answer[:50]}...'", flush=True)
                for j, step in enumerate(ro.steps):
                    print(f"      Step {j+1}: {step[:80]}...", flush=True)

        # Debug: check what the verifier would do
        from lgds.data.verifier_math import check_final_answer
        for ex_id, ro_list in rollouts_dict.items():
            # Find the original record
            orig = next(r for r in test_records if r["id"] == ex_id)
            ref_answer = orig["answer"]
            print(f"  Reference answer: {ref_answer[:100]}...", flush=True)
            for i, ro in enumerate(ro_list):
                raw_output = ro.raw
                print(f"    Raw output: {raw_output[:200]}...", flush=True)
                verified = check_final_answer(raw_output, ref_answer, domain)
                print(f"    Verified: {verified}", flush=True)
    except Exception as e:
        print(f"Error in test generation: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise

    # Now run on full dataset
    print(f"Generating {rollouts} rollouts per step for {len(records)} records...", flush=True)
    rollouts_dict = generate_traces(
        model=model,
        tokenizer=tokenizer,
        examples=records,
        config=config,
        domain=domain,
        batch_size=16,  # Use batch_size=16 
    )

    # Build enriched records from rollouts
    enriched_records = build_records(
        examples=records,
        rollouts=rollouts_dict,
        config=config,
        domain=domain,
    )

    # Save enriched records
    with open(output_path, "w") as f:
        for rec in enriched_records:
            f.write(json.dumps(rec) + "\n")

    print(f"Saved {len(enriched_records)} enriched records to {output_path}")
    volume.commit()
    return {"records": len(enriched_records), "path": output_path}


@app.function(
    image=image,
    volumes={"/vol/checkpoints": volume},
    secrets=[hf_secret],
    timeout=7200,
    gpu="A100",
    env={"TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
)
def generate_teacher_traces_small(
    data_path: str = "/vol/checkpoints/data/gsm8k_train.jsonl",
    output_path: str = "/vol/checkpoints/data/gsm8k_enriched_small.jsonl",
    model_name: str = "Qwen/Qwen3-1.7B",
    t_depth: int = 6,
    rollouts: int = 8,
    n_examples: int = 50,
):
    """Generate teacher traces on a small subset."""
    import os
    import json
    import torch
    import sys
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from lgds.data.teacher_generate import (
        generate_traces,
        build_records,
        TeacherConfig,
    )
    from lgds.data.verifier_math import check_final_answer

    print(f"[DEBUG] Starting generate_teacher_traces_small", flush=True)
    print(f"[DEBUG] data_path={data_path}, output_path={output_path}", flush=True)
    print(f"[DEBUG] model_name={model_name}, t_depth={t_depth}, rollouts={rollouts}, n_examples={n_examples}", flush=True)

    # Load data and take subset
    records = []
    with open(data_path) as f:
        for i, line in enumerate(f):
            if i >= n_examples:
                break
            records.append(json.loads(line))

    print(f"[DEBUG] Loaded {len(records)} examples", flush=True)
    if records:
        print(f"[DEBUG] First example: id={records[0]['id']}, problem={records[0]['problem'][:100]}...", flush=True)
        print(f"[DEBUG] First answer: {records[0]['answer'][:100]}...", flush=True)

    # Load model
    print(f"[DEBUG] Loading {model_name}...", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("[DEBUG] Tokenizer loaded", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print("[DEBUG] Model loaded", flush=True)
        model.eval()
        print(f"[DEBUG] Model loaded on device: {next(model.parameters()).device}", flush=True)
    except Exception as e:
        print(f"[DEBUG] Error loading model: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise

    config = TeacherConfig(
        n_rollouts=rollouts,
        t_max=t_depth,
        l_max=16,
        max_new_tokens=256,
        temperature=0.8,
        seed=0,
    )
    domain = records[0].get("domain", "gsm8k") if records else "gsm8k"
    print(f"[DEBUG] Domain: {domain}", flush=True)

    # Generate traces
    print(f"[DEBUG] Generating {rollouts} rollouts per step for {len(records)} records...", flush=True)
    rollouts_dict = generate_traces(
        model=model,
        tokenizer=tokenizer,
        examples=records,
        config=config,
        domain=domain,
        batch_size=16,
    )

    print(f"[DEBUG] Generated rollouts for {len(rollouts_dict)} examples", flush=True)
    for ex_id, ro_list in rollouts_dict.items():
        print(f"[DEBUG]   {ex_id}: {len(ro_list)} valid rollouts", flush=True)
        for i, ro in enumerate(ro_list):
            print(f"[DEBUG]     Rollout {i}: {len(ro.steps)} steps, final='{ro.final_answer[:50]}...'", flush=True)

    # Build enriched records
    print("[DEBUG] Building enriched records...", flush=True)
    enriched_records = build_records(
        examples=records,
        rollouts=rollouts_dict,
        config=config,
        domain=domain,
    )

    print(f"[DEBUG] Built {len(enriched_records)} enriched records", flush=True)

    # Save enriched records
    with open(output_path, "w") as f:
        for rec in enriched_records:
            f.write(json.dumps(rec) + "\n")

    print(f"[DEBUG] Saved {len(enriched_records)} enriched records to {output_path}")
    volume.commit()
    return {"records": len(enriched_records), "path": output_path}


@app.function(
    image=image,
    volumes={"/vol/checkpoints": volume},
    timeout=3600,
    gpu="T4",
)
def build_vocab(
    data_path: str,
    output_path: str,
    vocab_size: int = 8192,
    tokenizer_name: str = "Qwen/Qwen3-1.7B",
):
    """Build restricted vocabulary from teacher traces."""
    import json
    from lgds.data.build_restricted_vocab import build_restricted_vocab, RestrictedTokenizer
    from transformers import AutoTokenizer

    records = []
    with open(data_path) as f:
        for line in f:
            records.append(json.loads(line))

    base_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    vocab = build_restricted_vocab(records, base_tokenizer, vocab_size)

    # Save vocab
    vocab_data = {
        "vocab": vocab,
        "vocab_size": vocab_size,
        "tokenizer_name": tokenizer_name,
    }
    with open(output_path, "w") as f:
        json.dump(vocab_data, f)

    print(f"Built vocab of size {len(vocab)} at {output_path}")
    volume.commit()
    return {"vocab_size": len(vocab), "path": output_path}


@app.function(
    image=image,
    volumes={"/vol/checkpoints": volume},
    timeout=3600,
    gpu="T4",
)
def encode_records(
    data_path: str,
    vocab_path: str,
    output_path: str,
    tokenizer_name: str = "Qwen/Qwen3-1.7B",
    l_max: int = 16,
):
    """Encode records with restricted vocabulary."""
    import json
    from lgds.data.datasets import encode_records, load_records
    from lgds.data.build_restricted_vocab import RestrictedTokenizer
    from transformers import AutoTokenizer

    records = load_records(data_path)

    with open(vocab_path) as f:
        vocab_data = json.load(f)

    rtokenizer = RestrictedTokenizer(vocab_data["vocab"])
    base_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    encoded = encode_records(records, rtokenizer, base_tokenizer, l_max)

    with open(output_path, "w") as f:
        for rec in encoded:
            f.write(json.dumps(rec) + "\n")

    print(f"Encoded {len(encoded)} records to {output_path}")
    volume.commit()
    return {"records": len(encoded), "path": output_path}


@app.function(
    image=image,
    volumes={"/vol/checkpoints": volume},
    timeout=3600,
)
def list_data():
    """List files in data volume."""
    import os
    data_dir = "/vol/checkpoints/data"
    if not os.path.exists(data_dir):
        return {"files": []}
    files = []
    for root, dirs, filenames in os.walk(data_dir):
        for f in filenames:
            path = os.path.join(root, f)
            size = os.path.getsize(path)
            files.append({"path": path, "size": size})
    return {"files": files}


@app.function(
    image=image,
    volumes={"/vol/checkpoints": volume},
    timeout=3600,
    gpu="T4",
)
def create_test_subset(
    input_path: str = "/vol/checkpoints/data/gsm8k_train.jsonl",
    output_path: str = "/vol/checkpoints/data/gsm8k_train_small.jsonl",
    n_examples: int = 50,
):
    """Create a small test subset of the dataset."""
    import json
    import os

    records = []
    with open(input_path) as f:
        for i, line in enumerate(f):
            if i >= n_examples:
                break
            records.append(json.loads(line))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    print(f"Created test subset with {len(records)} examples at {output_path}")
    volume.commit()
    return {"records": len(records), "path": output_path}


# CLI
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m lgds.modal_data_prep <command> [args...]")
        print("Commands:")
        print("  prepare-gsm8k")
        print("  prepare-math")
        print("  generate-teacher <data_path> <output_path>")
        print("  build-vocab <data_path> <vocab_output>")
        print("  encode <data_path> <vocab_path> <output_path>")
        print("  list-data")
        sys.exit(1)

    cmd = sys.argv[1]

    with modal.enable_output():
        if cmd == "prepare-gsm8k":
            prepare_gsm8k_data.remote()
        elif cmd == "prepare-math":
            prepare_math_data.remote()
        elif cmd == "create-test-subset":
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
            create_test_subset.remote(n_examples=n)
        elif cmd == "generate-teacher-small":
            generate_teacher_traces_small.remote()
        elif cmd == "generate-teacher":
            if len(sys.argv) < 4:
                print("Usage: generate-teacher <data_path> <output_path>")
                sys.exit(1)
            generate_teacher_traces.remote(sys.argv[2], sys.argv[3])
        elif cmd == "build-vocab":
            if len(sys.argv) < 4:
                print("Usage: build-vocab <data_path> <vocab_output>")
                sys.exit(1)
            build_vocab.remote(sys.argv[2], sys.argv[3])
        elif cmd == "encode":
            if len(sys.argv) < 5:
                print("Usage: encode <data_path> <vocab_path> <output_path>")
                sys.exit(1)
            encode_records.remote(sys.argv[2], sys.argv[3], sys.argv[4])
        elif cmd == "list-data":
            result = list_data.remote()
            for f in result["files"]:
                print(f"  {f['path']} ({f['size']} bytes)")
        else:
            print(f"Unknown command: {cmd}")
            sys.exit(1)