"""Choose a DPO checkpoint on questions kept out of training.

The eval loss does not work for this: it kept falling while the DPO runs started to repeat
themselves or lost quality. The rule used here:
  1. Eligible: checkpoints with no more answers that loop or hit the token limit than the SFT model.
  2. Among these, the highest mean of the four judge criteria; ties go to the earlier checkpoint.
  3. If none is eligible: the fewest such answers; ties go to the earlier checkpoint.

  python -m src.dev_check make --sft_data data/gdpr_sft_combined.jsonl --output data/gdpr_dev.jsonl
      Write the dev questions: the first 64 rows of the validation split of src.sft_train, so the
      SFT model has not seen them. Pass the file to src.dpo_train as --exclude_path.

  python -m src.dev_check run --dev data/gdpr_dev.jsonl --adapters <sft> <run>/checkpoint-* \\
      --output_dir eval/dev_dpo
      Answer the dev questions with every adapter (batched, near-greedy as in src.eval), count the
      bad answers and write eval_<adapter>.csv for src.judge. The first adapter is the SFT model,
      for comparison; it is never selected.

  python -m src.dev_check select --dev_dir eval/dev_dpo --copy_selected_to models/<name>
      Apply the rule. If judge scores are missing, print the src.judge commands that make them and
      exit with status 3. Needs no GPU.

The 63 held-out questions are not used here: choosing on them would bias the final evaluation.
"""
import argparse
import csv
import json
import os
import re
import shutil
import sys

from . import config
from .compare_results import is_looping
from .prompts import question_text, user_message

DEV_SIZE = 64
DEV_JUDGE_MODEL = "gpt-4o-mini"  # cheaper than the judge of the final evaluation
NEEDS_JUDGE = 3  # exit status of select when judge scores are missing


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


def label_of(path):
    return re.sub(r"[^\w.-]+", "_", path.strip("./"))


def eligible_checkpoints(results):
    """Checkpoints with no more bad answers than the SFT model, which is results[0]."""
    return [r for r in results[1:] if r["loop_or_cut"] <= results[0]["loop_or_cut"]]


def choose(results, scores):
    """Apply the rule in the module docstring. scores maps an adapter path to its judge mean."""
    eligible = eligible_checkpoints(results)
    if not eligible:
        return min(results[1:], key=lambda r: (r["loop_or_cut"], r["step"]))
    if len(eligible) == 1:
        return eligible[0]
    return min(eligible, key=lambda r: (-scores[r["adapter"]], r["step"]))


def read_judge(dev_dir, result):
    """Return (mean of the four criteria, judge model), or None if not every answer is judged."""
    import pandas as pd

    from .judge import CRITERIA, _sha256, run_file_path

    label = label_of(result["adapter"])
    path = os.path.join(dev_dir, f"judge_{label}.csv")
    if not os.path.exists(path):
        return None
    judged = pd.read_csv(path)
    if len(judged) != result["n"]:
        return None
    with open(run_file_path(path), encoding="utf-8") as f:
        settings = json.load(f)["settings"]
    if settings["input_csv_sha256"] != _sha256(os.path.join(dev_dir, f"eval_{label}.csv")):
        raise SystemExit(f"{path} was made for other answers; delete it and judge again.")
    return float(judged[CRITERIA].mean().mean()), settings["judge_model"]


def select(args):
    with open(os.path.join(args.dev_dir, "dev_check.json"), encoding="utf-8") as f:
        results = json.load(f)["results"]
    judged = {r["adapter"]: read_judge(args.dev_dir, r) for r in results}
    eligible = eligible_checkpoints(results)
    missing = [r["adapter"] for r in eligible if judged[r["adapter"]] is None]
    if len(eligible) > 1 and missing:
        print("These judge scores are needed first (OPENAI_API_KEY; add --resume to continue one):")
        for adapter in missing:
            name = os.path.join(args.dev_dir, "{}_" + label_of(adapter) + ".csv")
            print(f"  python -m src.judge --judge_model {DEV_JUDGE_MODEL} "
                  f"--input_csv {name.format('eval')} --output_csv {name.format('judge')}")
        return NEEDS_JUDGE
    if len({v[1] for a, v in judged.items() if v and a in {r["adapter"] for r in eligible}}) > 1:
        raise SystemExit("The checkpoints were scored by different judge models.")

    scores = {a: v[0] for a, v in judged.items() if v}
    chosen = choose(results, scores)["adapter"]
    for r in results:
        score = f"{scores[r['adapter']]:.3f}" if r["adapter"] in scores else "-"
        mark = "SFT" if r is results[0] else "eligible" if r in eligible else ""
        print(f"{r['adapter']}: loop or cut {r['loop_or_cut']}/{r['n']}, judge mean {score} {mark}")
    print("SELECTED", chosen)
    record = {"selected": chosen, "results": [{**r, "judge_mean": scores.get(r["adapter"])} for r in results]}
    with open(os.path.join(args.dev_dir, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    if args.copy_selected_to:
        os.makedirs(args.copy_selected_to, exist_ok=True)
        shutil.copy2(os.path.join(args.dev_dir, "selection.json"), args.copy_selected_to)
        # The weights go last: their presence marks the folder as complete
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(os.path.join(chosen, name), args.copy_selected_to)
    return 0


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
        with open(os.path.join(args.output_dir, f"eval_{label_of(path)}.csv"), "w",
                  encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "prompt", "reference", "prediction", "new_tokens", "hit_limit"])
            for k, (ex, a) in enumerate(zip(dev, answers)):
                writer.writerow([k, question_text(ex["instruction"], ex.get("input")), ex["output"],
                                 a["text"], a["new_tokens"], a["cut"]])

    record = {"dev": args.dev, "max_new_tokens": args.max_new_tokens, "results": results}
    with open(os.path.join(args.output_dir, "dev_check.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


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
    p.add_argument("--max_new_tokens", type=int, default=1536)
    p.add_argument("--batch_size", type=int, default=32)
    p = sub.add_parser("select")
    p.add_argument("--dev_dir", required=True, help="The --output_dir of run, with the judge files")
    p.add_argument("--copy_selected_to", default=None)
    args = parser.parse_args()
    sys.exit({"make": make, "run": run, "select": select}[args.command](args))
