"""
Merge a LoRA/QLoRA adapter into the base Gemma-2-2B-it weights and push the
full (merged) model + tokenizer + model card to the Hugging Face Hub.

Everything goes up in one commit, so the card always describes the weights next to it.
The Gemma Terms of Use (Section 3.1) require a NOTICE file and a copy of the terms
to accompany distributed derivatives, so both are part of that commit.

Usage (HF_TOKEN in .env):
    # Merge only, to check the result first
    python -m src.push_to_hub --adapter_path ./models/gemma-2b-gdpr-dpo-v3b-external \\
        --merged_dir ./models/merged-v3b-external --no_push
    # Upload that folder
    python -m src.push_to_hub --merged_dir ./models/merged-v3b-external
"""
import argparse
import os
import shutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import HfApi
from . import config


GEMMA_LICENSE_DIR = os.path.join(config.PROJECT_ROOT, "licenses", "gemma")
GEMMA_LICENSE_FILES = ("NOTICE", "GEMMA_TERMS_OF_USE.md")


def merge(adapter_path, merged_dir):
    """Write the merged bf16 model and the tokenizer to merged_dir."""
    if not os.path.isfile(os.path.join(adapter_path, "adapter_config.json")):
        raise FileNotFoundError(f"adapter_config.json missing in {adapter_path}")
    if os.path.isdir(merged_dir) and os.listdir(merged_dir):
        raise FileExistsError(f"{merged_dir} is not empty; delete it or choose another --merged_dir")

    config.ensure_base_model()
    base_path = config.BASE_MODEL_PATH
    # On CPU: a one-shot merge needs no GPU, and this avoids disk offload on small machines
    print(f"Loading base model from {base_path} (device=cpu, dtype=bf16)")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path,
        torch_dtype=torch.bfloat16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
        attn_implementation="eager",     # Gemma-2 sliding-window compat
    )
    print(f"Merging adapter from {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path, device_map={"": "cpu"})
    model = model.merge_and_unload()
    model.config._name_or_path = config.BASE_MODEL_NAME  # not the local path: config.json is published
    model.save_pretrained(merged_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_path).save_pretrained(merged_dir)
    print(f"Merged model saved to {merged_dir}")


def push(args):
    if not os.path.isfile(os.path.join(args.merged_dir, "config.json")):
        raise FileNotFoundError(f"No merged model in {args.merged_dir}; pass --adapter_path to make it")
    shutil.copy2(args.model_card, os.path.join(args.merged_dir, "README.md"))
    for name in GEMMA_LICENSE_FILES:
        shutil.copy2(os.path.join(GEMMA_LICENSE_DIR, name), args.merged_dir)

    api = HfApi(token=config.HF_TOKEN)
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    print(f"Uploading {args.merged_dir} to {args.repo_id}")
    commit = api.upload_folder(
        repo_id=args.repo_id,
        folder_path=args.merged_dir,
        commit_message=args.commit_message,
        # Shards of the previous model that are not replaced. "*" also matches "/", so a plain
        # "*.safetensors" would delete the files under adapters/ too.
        delete_patterns=["model*.safetensors"],
    )
    print(f"Upload complete: {commit.commit_url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter and push full model to Hugging Face Hub"
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Trained adapter to merge into --merged_dir; leave out to upload an existing --merged_dir",
    )
    parser.add_argument(
        "--merged_dir", type=str, required=True, help="Folder for the merged model (about 5 GB)"
    )
    parser.add_argument("--no_push", action="store_true", help="Merge only")
    parser.add_argument(
        "--repo_id",
        type=str,
        default="cycloevan/gdpr_gemma-2-2b",
        help="Target Hugging Face repo id (org_or_user/name)",
    )
    parser.add_argument(
        "--model_card",
        type=str,
        default=os.path.join(config.PROJECT_ROOT, "HF_model_card.md"),
        help="Path to the model card markdown to upload as README.md",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the repo as private if it does not exist (an existing repo keeps its visibility)",
    )
    parser.add_argument("--commit_message", type=str, default="Update merged model and model card")
    args = parser.parse_args()
    if args.adapter_path:
        merge(args.adapter_path, args.merged_dir)
    if not args.no_push:
        push(args)
