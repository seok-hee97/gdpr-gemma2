"""
정량적 성능 평가 (ROUGE, BLEU, BertScore).

Answers are written to the CSV one at a time, so an interrupted run can be
continued with --resume. The run's settings are saved next to the CSV
(<name>.run.json); --resume refuses to continue a file made with other settings.
"""
import argparse
import csv
import gc
import hashlib
import json
import os

import pandas as pd
from tqdm import tqdm

from . import config
from .prompts import question_text

HELD_OUT_DATASET = "sims2k/GDPR_QA_instruct_eval_dataset"
TRAINING_DATASET = "sims2k/GDPR_QA_instruct_dataset"
COLUMNS = ["id", "prompt", "reference", "prediction", "new_tokens", "hit_limit"]
TEMPERATURE = 0.1
TOP_P = 0.2


def resolve_output_path(name):
    """A bare file name goes under EVAL_RESULTS_DIR; a path with a directory is used as is."""
    return name if os.path.dirname(name) else os.path.join(config.EVAL_RESULTS_DIR, name)


def run_file_path(output_path):
    return os.path.splitext(output_path)[0] + ".run.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_identity(model_path):
    """What identifies the evaluated weights: the base model name, or the adapter's hash."""
    if os.path.realpath(model_path) == os.path.realpath(config.BASE_MODEL_PATH):
        return {"model": config.BASE_MODEL_NAME, "adapter_sha256": None}
    weights = os.path.join(model_path, "adapter_model.safetensors")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"No adapter_model.safetensors in {model_path}")
    return {"model": os.path.realpath(model_path), "adapter_sha256": _sha256(weights)}


def _dataset_sha256(dataset):
    h = hashlib.sha256()
    for example in dataset:
        h.update(json.dumps([example["instruction"], example.get("input"), example["output"]]).encode())
    return h.hexdigest()


def build_settings(args, model_path, dataset):
    return {
        **_model_identity(model_path),
        "base_model": config.BASE_MODEL_NAME,
        "quantized_4bit": bool(config.USE_QUANTIZATION),
        "dataset_name": args.dataset_name,
        "split": args.split,
        "dataset_sha256": _dataset_sha256(dataset),
        "num_rows": len(dataset),
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        # Earlier runs (before 2026-12-15) sent "<bos><bos>..." because the pipeline added a second <bos>
        "prompt_bos": args.prompt_bos,
        "prompt_format": args.prompt_format,
    }


def build_prompt(example):
    return question_text(example["instruction"], example.get("input"))


def prepare_output(args, output_path, settings):
    """Return the ids already answered. Refuse to mix runs made with different settings."""
    run_path = run_file_path(output_path)
    exists = os.path.exists(output_path)
    if exists and not args.resume:
        raise SystemExit(
            f"{output_path} already exists. Pass --resume to continue it, "
            "or choose another --output_csv."
        )
    if not exists:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(run_path, "w") as f:
            json.dump({"settings": settings}, f, indent=2)
        with open(output_path, "w", newline="") as f:
            csv.writer(f).writerow(COLUMNS)
        return set()

    if not os.path.exists(run_path):
        raise SystemExit(
            f"{run_path} is missing, so the settings of {output_path} are unknown. "
            "Start a new file instead of resuming this one."
        )
    with open(run_path) as f:
        saved = json.load(f)["settings"]
    # Runs made before prompt_format was recorded used the system prompt
    saved.setdefault("prompt_format", "system")
    diff = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
    if diff:
        lines = "\n".join(f"  {k}: saved={a!r} now={b!r}" for k, (a, b) in diff.items())
        raise SystemExit(f"Cannot resume {output_path}: the settings changed.\n{lines}")
    done = pd.read_csv(output_path, keep_default_na=False)
    return set(done["id"].astype(int))


def append_row(output_path, row):
    with open(output_path, "a", newline="") as f:
        csv.writer(f).writerow([row[c] for c in COLUMNS])
        f.flush()
        os.fsync(f.fileno())


def compute_metrics(predictions, references):
    from evaluate import load

    rouge = load("rouge").compute(predictions=predictions, references=references)
    bleu = load("bleu").compute(predictions=predictions, references=[[r] for r in references])
    bert = load("bertscore").compute(
        predictions=predictions, references=references, lang="en", model_type=config.BERT_SCORE_MODEL
    )
    return {
        "rougeL": rouge["rougeL"],
        "bleu": bleu["bleu"],
        "bertscore_f1": sum(bert["f1"]) / len(bert["f1"]),
    }


def run_evaluation(args):
    from datasets import load_dataset
    from transformers import set_seed
    from .inference import GDPRInference, resolve_model_path

    model_path = resolve_model_path(args.model_path)
    print(f"--- Starting Evaluation for {model_path} ---")
    if args.dataset_name == TRAINING_DATASET:
        print(
            f"WARNING: {TRAINING_DATASET} was used to train the fine-tuned models. "
            f"Scores on it are not held-out results; use {HELD_OUT_DATASET}."
        )

    dataset = load_dataset(args.dataset_name, split=args.split, cache_dir=config.DATASET_CACHE_DIR)
    output_path = resolve_output_path(args.output_csv)
    settings = build_settings(args, model_path, dataset)
    done = prepare_output(args, output_path, settings)

    todo = [i for i in range(len(dataset)) if i not in done]
    if args.limit is not None:
        todo = [i for i in todo if i < args.limit]
    print(f"{len(done)} of {len(dataset)} already answered, {len(todo)} to generate.")

    if todo:
        infer = GDPRInference(model_path=model_path, prompt_bos=args.prompt_bos,
                              prompt_format=args.prompt_format)
        for i in tqdm(todo):
            example = dataset[i]
            prompt = build_prompt(example)
            # Own seed and own cache per question, so an answer does not depend on the questions
            # before it or on where a resumed run started
            set_seed(args.seed + i)
            infer.reset_cache()
            out = infer.generate_with_stats(
                prompt, max_new_tokens=args.max_new_tokens, temperature=TEMPERATURE, top_p=TOP_P
            )
            append_row(output_path, {
                "id": i,
                "prompt": prompt,
                "reference": example["output"],
                "prediction": out["text"],
                "new_tokens": out["new_tokens"],
                "hit_limit": out["hit_limit"],
            })
        # Free the generator before the scoring models load
        del infer
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    df = pd.read_csv(output_path, keep_default_na=False).sort_values("id")
    print(f"Answers saved to {output_path} ({len(df)} of {len(dataset)} rows)")
    if len(df) < len(dataset):
        print("Not all questions are answered yet; scores are computed only on a complete run.")
        return None

    hit_limit = df["hit_limit"].astype(str).str.lower().eq("true")
    print("Calculating scores...")
    metrics = compute_metrics(df["prediction"].tolist(), df["reference"].tolist())
    metrics.update({
        "n": len(df),
        "hit_limit": int(hit_limit.sum()),
        "mean_new_tokens": float(df["new_tokens"].astype(int).mean()),
    })

    print("\n--- Evaluation Results ---")
    print(f"ROUGE-L: {metrics['rougeL']:.4f}")
    print(f"BLEU: {metrics['bleu']:.4f}")
    print(f"BertScore F1 (avg): {metrics['bertscore_f1']:.4f}")
    print(f"Answers cut at {args.max_new_tokens} tokens: {metrics['hit_limit']} of {metrics['n']}")

    run_path = run_file_path(output_path)
    with open(run_path) as f:
        record = json.load(f)
    record["metrics"] = metrics
    with open(run_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Scores saved to {run_path}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GDPR Model Performance")
    parser.add_argument("--model_path", type=str, default="final",
                        help="Adapter folder, or final (the published model, default), base, sft or dpo")
    parser.add_argument("--dataset_name", type=str, default=HELD_OUT_DATASET,
                        help="Default: the held-out set; none of its questions are in the training data")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output_csv", type=str, default="evaluation_results_comprehensive.csv")
    parser.add_argument("--max_new_tokens", type=int, default=1536,
                        help="56 of the 63 held-out references are longer than 512 tokens; the longest is 1,286")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true",
                        help="Continue an existing output CSV made with the same settings")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only answer questions with id < LIMIT (for a quick check)")
    parser.add_argument("--prompt_bos", choices=["single", "double"], default="single",
                        help="double: send '<bos><bos>' as the models trained before 2026-12-16 saw "
                             "in training (comparison runs only; single is correct)")
    parser.add_argument("--prompt_format", choices=["system", "question"], default="system",
                        help="question: the bare question, as the models trained before 2026-12-16 "
                             "saw in training (comparison runs only); see src/prompts.py")

    args = parser.parse_args()
    run_evaluation(args)
