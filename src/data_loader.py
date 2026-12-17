import os
from datasets import load_dataset
from transformers import AutoTokenizer
from . import config
from .prompts import question_text, user_message


def get_gdpr_dataset(tokenizer: AutoTokenizer, split='train[:]', local_path: str | None = None):
    """Load the GDPR dataset and format it for SFT (dpo_train.py prepares its own pairs).

    Args:
        tokenizer: HF tokenizer with chat template.
        split: HF split spec (used only when loading the HF dataset).
        local_path: If provided, load JSONL from this local path instead of HF.
                    JSONL must have fields: instruction, input, output.
    """
    if local_path:
        if not os.path.isfile(local_path):
            raise FileNotFoundError(f"Local dataset not found: {local_path}")
        print(f"Loading local JSONL: {local_path}")
        dataset = load_dataset("json", data_files=local_path, split="train")
    else:
        print(f"Loading HF dataset: sims2k/GDPR_QA_instruct_dataset[{split}]")
        dataset = load_dataset(
            "sims2k/GDPR_QA_instruct_dataset",
            split=split,
            cache_dir=config.DATASET_CACHE_DIR,
        )

    def format_sft(example):
        """Format for Supervised Fine-Tuning (Prompt + Response)."""
        response = example['output']

        # Same user message as at inference (prompts.py)
        user_content = user_message(question_text(example['instruction'], example.get('input')))
        messages = [
            {"role": "user", "content": user_content},
            {"role": "model", "content": response},
        ]
        return {"text": tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )}

    return dataset.map(format_sft, remove_columns=dataset.column_names)
