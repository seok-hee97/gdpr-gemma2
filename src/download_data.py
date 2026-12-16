"""Download the training data of the published model from the Hugging Face Hub.

    python -m src.download_data

Writes data/gdpr_sft_combined.jsonl (2,277 question-answer pairs for SFT) and
data/gdpr_targeted_dpo.jsonl (2,277 pairs with targeted rejections for DPO), the two files
that scripts/retrain_runpod.sh needs. The row order is the original one; the validation split
and the dev questions depend on it. Files that already exist are left alone.
"""
import json
import os

from datasets import load_dataset

from . import config

FILES = {
    "gdpr_sft_combined.jsonl": "cycloevan/gdpr-sft-2277-combined",
    "gdpr_targeted_dpo.jsonl": "cycloevan/gdpr-dpo-2277-targeted",
}


def download(data_dir=config.DATA_DIR):
    for name, repo in FILES.items():
        path = os.path.join(data_dir, name)
        if os.path.exists(path):
            print(f"{path} exists, left as it is")
            continue
        dataset = load_dataset(repo, split="train")
        with open(path + ".partial", "w", encoding="utf-8") as f:
            for row in dataset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(path + ".partial", path)
        print(f"{path}: {len(dataset)} rows from {repo}")


if __name__ == "__main__":
    download()
