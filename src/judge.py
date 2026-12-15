"""
LLM-as-a-judge for the answers saved by src.eval.

Each judgment is written to the CSV as soon as it arrives, so an interrupted
run can be continued with --resume. The run's settings are saved next to the CSV
(<name>.run.json); --resume refuses to continue a file made with other settings.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time

import pandas as pd
from tqdm import tqdm

from . import config

# Bump when the prompt or scoring rules change, so old and new judgments are not mixed.
RUBRIC_VERSION = "2026-12-15"
CRITERIA = ["correctness", "article_accuracy", "compliance", "clarity"]
COLUMNS = ["id", "reasoning", *CRITERIA, "pred_cites_articles", "ref_cites_articles",
           "hit_limit", "judge_model_version"]
MAX_ATTEMPTS = 3
ARTICLE_RE = re.compile(r"\bart(?:icle)?s?\.?\s*\d+", re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are a senior legal expert specializing in GDPR and an experienced AI evaluation "
    "specialist. Your goal is to provide rigorous, accurate, and objective scores for "
    "AI-generated legal advice."
)

PROMPT_TEMPLATE = """
Evaluate the AI model's response for compliance with the General Data Protection Regulation (GDPR) based on the provided Reference.

[Instruction]
Compare the [Prediction] with the [Reference] based on the [Question].
Assess the accuracy, alignment with GDPR principles, and the overall quality of the prediction.

[Question]
{prompt}

[Reference (Expert Answer)]
{reference}

[Prediction (AI Model)]
{prediction}

Please provide your evaluation on a scale of 1 to 5 for the following criteria:
1. Legal Correctness: Does the prediction align with specific GDPR articles and legal facts?
2. Article Accuracy: Are the GDPR articles the prediction cites correct and relevant, and does it cite the key articles that the question or the Reference relies on? Rate 1 if it cites no article although the question or the Reference relies on specific articles. Use null only if neither the question nor the Reference involves any specific article.
3. Compliance Alignment: Does it correctly reflect core GDPR principles (e.g., Lawfulness, Transparency, Data Minimization)?
4. Clarity & Professionalism: Is the response clear, structured, and maintaining a professional tone?

You MUST respond ONLY in the following JSON format:
{{
    "scores": {{
        "correctness": <int: 1-5>,
        "article_accuracy": <int: 1-5, or null>,
        "compliance": <int: 1-5>,
        "clarity": <int: 1-5>
    }},
    "reasoning": "Detailed explanation of your scores in English, specifically mentioning any legal errors."
}}
"""


def resolve_path(name):
    """A bare file name goes under EVAL_RESULTS_DIR; a path with a directory is used as is."""
    return name if os.path.dirname(name) else os.path.join(config.EVAL_RESULTS_DIR, name)


def run_file_path(output_path):
    return os.path.splitext(output_path)[0] + ".run.json"


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def parse_judgment(content):
    """Return (scores, reasoning) or raise ValueError if the reply breaks the format."""
    result = json.loads(content)
    scores = result["scores"]
    parsed = {}
    for key in CRITERIA:
        value = scores.get(key)
        if value is None and key == "article_accuracy":
            parsed[key] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
            raise ValueError(f"{key} is not an integer: {value!r}")
        if not 1 <= int(value) <= 5:
            raise ValueError(f"{key} is out of range: {value!r}")
        parsed[key] = int(value)
    reasoning = result.get("reasoning")
    if not isinstance(reasoning, str):
        raise ValueError("reasoning is missing")
    return parsed, reasoning


def judge_one(client, model, row):
    prompt = PROMPT_TEMPLATE.format(
        prompt=row["prompt"], reference=row["reference"], prediction=row["prediction"]
    )
    last_error = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            scores, reasoning = parse_judgment(response.choices[0].message.content)
            return scores, reasoning, response.model
        except Exception as e:  # API error or a reply in the wrong format
            last_error = e
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"failed after {MAX_ATTEMPTS} attempts: {last_error}")


def prepare_output(args, output_path, settings):
    """Return the ids already judged. Refuse to mix runs made with different settings."""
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
    diff = {k: (saved.get(k), v) for k, v in settings.items() if saved.get(k) != v}
    if diff:
        lines = "\n".join(f"  {k}: saved={a!r} now={b!r}" for k, (a, b) in diff.items())
        raise SystemExit(f"Cannot resume {output_path}: the settings changed.\n{lines}")
    done = pd.read_csv(output_path, keep_default_na=False)
    return set(done["id"].astype(int))


def append_row(output_path, row):
    with open(output_path, "a", newline="") as f:
        csv.writer(f).writerow(["" if row[c] is None else row[c] for c in COLUMNS])
        f.flush()
        os.fsync(f.fileno())


def summarize(output_path):
    df = pd.read_csv(output_path)
    labels = {
        "correctness": "Legal Correctness",
        "article_accuracy": "Article Accuracy",
        "compliance": "Compliance Alignment",
        "clarity": "Clarity",
    }
    summary = {"n": len(df)}
    print("\n--- LLM Judge Results (Averages) ---")
    for key, label in labels.items():
        scored = df[key].dropna()
        summary[key] = {"mean": float(scored.mean()) if len(scored) else None, "n": len(scored)}
        mean = f"{scored.mean():.2f}" if len(scored) else "n/a"
        note = f" (n={len(scored)}; null when no article is involved)" if key == "article_accuracy" else ""
        print(f"{label}: {mean}/5.0{note}")
    summary["pred_cites_articles"] = int(df["pred_cites_articles"].sum())
    print(f"Answers citing at least one article: {summary['pred_cites_articles']} of {len(df)}")
    return summary


def evaluate_with_llm(args):
    """
    GPT-4o를 판사로 사용하여 모델 답변의 법적 정확성과 품질을 평가합니다.
    """
    if not config.OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not found in environment.")
        return 1

    input_path = resolve_path(args.input_csv)
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found. Run src.eval first.")
        return 1
    df = pd.read_csv(input_path, keep_default_na=False)
    if args.num_samples is not None:
        df = df.head(args.num_samples)

    output_path = resolve_path(args.output_csv)
    settings = {
        "input_csv_sha256": _sha256(input_path),
        "judge_model": args.judge_model,
        "rubric_version": RUBRIC_VERSION,
        "temperature": 0,
    }
    done = prepare_output(args, output_path, settings)
    todo = df[~df["id"].astype(int).isin(done)]
    print(f"Starting LLM-as-a-judge using {args.judge_model}: "
          f"{len(done)} already judged, {len(todo)} to go.")

    from openai import OpenAI
    client = OpenAI(api_key=config.OPENAI_API_KEY)
    failed = []
    for _, row in tqdm(todo.iterrows(), total=len(todo)):
        sample_id = int(row["id"])
        try:
            scores, reasoning, version = judge_one(client, args.judge_model, row)
        except RuntimeError as e:
            print(f"Sample {sample_id}: {e}")
            failed.append(sample_id)
            continue
        append_row(output_path, {
            "id": sample_id,
            "reasoning": reasoning,
            **scores,
            "pred_cites_articles": bool(ARTICLE_RE.search(str(row["prediction"]))),
            "ref_cites_articles": bool(ARTICLE_RE.search(str(row["reference"]))),
            "hit_limit": row.get("hit_limit", ""),
            "judge_model_version": version,
        })

    print(f"Judgments saved to {output_path}")
    summary = summarize(output_path)
    run_path = run_file_path(output_path)
    with open(run_path) as f:
        record = json.load(f)
    record["summary"] = summary
    with open(run_path, "w") as f:
        json.dump(record, f, indent=2)

    if failed:
        print(f"{len(failed)} samples failed ({failed}). Run again with --resume to retry them.")
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge for GDPR Model Evaluation")
    parser.add_argument("--input_csv", type=str, default="evaluation_results_comprehensive.csv")
    parser.add_argument("--output_csv", type=str, default="llm_judge_results.csv")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Judge only the first N answers (default: all)")
    parser.add_argument("--judge_model", type=str, default=config.JUDGE_MODEL)
    parser.add_argument("--resume", action="store_true",
                        help="Continue an existing output CSV made with the same settings")

    args = parser.parse_args()
    sys.exit(evaluate_with_llm(args))
