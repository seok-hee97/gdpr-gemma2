"""Choose a DPO checkpoint by how often it repeats itself on questions kept out of training.

The eval loss does not show this: an earlier DPO run reached 98% preference accuracy after 100
steps and its eval loss kept falling, while the likelihood of the good answers collapsed.

  python -m src.dev_check make --sft_data data/gdpr_sft_combined.jsonl --output data/gdpr_dev.jsonl
      Write the dev questions: the first 64 rows of the validation split of src.sft_train, so the
      SFT model has not seen them. Pass the file to src.dpo_train as --exclude_path.

  python -m src.dev_check run --dev data/gdpr_dev.jsonl --adapters <sft> <run>/checkpoint-* \\
      --output_dir eval/dev_dpo --copy_selected_to models/<name>
      Answer the dev questions with every adapter (batched, near-greedy as in src.eval) and select
      the checkpoint with the fewest answers that loop or hit the token limit; ties go to the
      later checkpoint. The first adapter is the SFT model, for comparison; it is never selected.

The 63 held-out questions are not used here: choosing on them would bias the final evaluation.
"""
import argparse
import json
import os
import re
import shutil

from . import config
from .compare_results import is_looping
from .prompts import question_text, user_message

DEV_SIZE = 64


def make(args):
    from datasets import load_dataset

    # The same split as src.sft_train: it depends only on the number of rows and the seed
    dataset = load_dataset("json", data_files=args.sft_data, split="train")
    dev = dataset.train_test_split(test_size=0.1, seed=42)["test"]
    dev = dev.select(range(min(args.size, len(dev))))
    with open(args.output, "w", encoding="utf-8") as f:
        for ex in dev:
            row = {k: ex.get(k) for k in ("instruction", "input", "output")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(dev)} dev questions written to {args.output}")


def step_of(path):
    match = re.search(r"checkpoint-(\d+)/*$", path)
    return int(match.group(1)) if match else -1


def select(results):
    """Fewest bad answers; ties go to the later checkpoint. results[0] is the SFT model."""
    return min(results[1:], key=lambda r: (r["loop_or_cut"], -r["step"]))


def run(args):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

    from .eval import TEMPERATURE, TOP_P

    config.ensure_base_model()
    with open(args.dev, encoding="utf-8") as f:
        dev = [json.loads(line) for line in f if line.strip()]
    adapters = [args.adapters[0]] + sorted(args.adapters[1:], key=step_of)

    tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_PATH, padding_side="left")
    load_kwargs = {
        "torch_dtype": config.TORCH_DTYPE,
        "device_map": {"": 0} if config.DEVICE == "cuda" else None,
    }
    if config.USE_QUANTIZATION:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=config.TORCH_DTYPE,
        )
    base = AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL_PATH, attn_implementation="eager", **load_kwargs
    )
    stop_ids = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")}
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message(question_text(ex["instruction"], ex.get("input")))}],
            tokenize=False, add_generation_prompt=True,
        )
        for ex in dev
    ]

    os.makedirs(args.output_dir, exist_ok=True)
    model, results = None, []
    for i, path in enumerate(adapters):
        name = f"a{i}"
        if model is None:
            model = PeftModel.from_pretrained(base, path, adapter_name=name)
        else:
            model.load_adapter(path, adapter_name=name)
            model.set_adapter(name)
        model.eval()
        answers = []
        for start in range(0, len(prompts), args.batch_size):
            # The template already starts with <bos>
            batch = tokenizer(prompts[start:start + args.batch_size], return_tensors="pt",
                              padding=True, add_special_tokens=False).to(model.device)
            set_seed(42 + start)
            with torch.no_grad():
                out = model.generate(
                    **batch, max_new_tokens=args.max_new_tokens, do_sample=True,
                    temperature=TEMPERATURE, top_p=TOP_P, pad_token_id=tokenizer.pad_token_id,
                )
            for ids in out[:, batch["input_ids"].shape[1]:].tolist():
                end = next((k for k, t in enumerate(ids) if t in stop_ids), None)
                kept = ids if end is None else ids[:end]
                answers.append({"text": tokenizer.decode(kept, skip_special_tokens=True).strip(),
                                "new_tokens": len(kept), "cut": end is None})
        loops = [is_looping(a["text"]) for a in answers]
        results.append({
            "adapter": path, "step": step_of(path), "n": len(answers),
            "loops": sum(loops), "cut": sum(a["cut"] for a in answers),
            "loop_or_cut": sum(l or a["cut"] for l, a in zip(loops, answers)),
            "mean_new_tokens": round(sum(a["new_tokens"] for a in answers) / len(answers), 1),
        })
        print(results[-1], flush=True)
        label = re.sub(r"[^\w.-]+", "_", path.strip("./"))
        with open(os.path.join(args.output_dir, f"answers_{label}.jsonl"), "w", encoding="utf-8") as f:
            for ex, a in zip(dev, answers):
                f.write(json.dumps({"instruction": ex["instruction"], **a}, ensure_ascii=False) + "\n")

    record = {"dev": args.dev, "max_new_tokens": args.max_new_tokens, "results": results}
    if len(results) > 1:
        record["selected"] = select(results)["adapter"]
        print("SELECTED", record["selected"])
    with open(os.path.join(args.output_dir, "dev_check.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    if args.copy_selected_to and "selected" in record:
        os.makedirs(args.copy_selected_to, exist_ok=True)
        # The weights go last: their presence marks the folder as complete
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(os.path.join(record["selected"], name), args.copy_selected_to)
        shutil.copy2(os.path.join(args.output_dir, "dev_check.json"), args.copy_selected_to)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Choose a DPO checkpoint on dev questions")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("make")
    p.add_argument("--sft_data", default="data/gdpr_sft_combined.jsonl")
    p.add_argument("--output", default="data/gdpr_dev.jsonl")
    p.add_argument("--size", type=int, default=DEV_SIZE)
    p = sub.add_parser("run")
    p.add_argument("--dev", default="data/gdpr_dev.jsonl")
    p.add_argument("--adapters", nargs="+", required=True, help="The SFT adapter, then the checkpoints")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--copy_selected_to", default=None)
    p.add_argument("--max_new_tokens", type=int, default=1536)
    p.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    {"make": make, "run": run}[args.command](args)
