"""
Compare the models evaluated by src.eval (and judged by src.judge) on the same questions.

    python -m src.compare_results --dir eval/heldout --output eval/heldout/summary.md

For each model: automatic scores (from eval_<model>.run.json), answers cut at the token
limit, looping answers, GDPR article citations checked against the reference, and the
judge's means. Judge scores of every model are compared with the baseline model by a
paired sign-flip permutation test over the questions both were judged on.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

CRITERIA = ["correctness", "article_accuracy", "compliance", "clarity"]
LABELS = {"correctness": "Correctness", "article_accuracy": "Article", "compliance": "Compliance",
          "clarity": "Clarity"}
# "Article 6(1)(f)", "Art. 9", "Articles 12, 13 and 14", "Articles 15-22"
CITE_RE = re.compile(
    r"\bart(?:icle)?s?\.?\s*(\d+(?:\(\w+\))*(?:\s*(?:,|and|or|&|to|-|–)\s*\d+(?:\(\w+\))*)*)",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<![(\w])(\d+)")  # numbers outside the paragraph brackets
GDPR_ARTICLES = 99


def cited_articles(text):
    """Article numbers cited in a text (paragraphs dropped: 6(1)(f) -> 6)."""
    found = set()
    for group in CITE_RE.findall(str(text)):
        found.update(int(n) for n in NUMBER_RE.findall(group))
    return found


def is_looping(text, n=6, times=10):
    """True if some n-word sequence occurs at least `times` times. Digits are normalised first,
    so "Article 82(133), Article 82(134), ..." counts as a repetition. Calibrated on the old
    outputs: 6-9 repeats are often a long list with repeated phrasing, 10 or more are loops."""
    words = re.sub(r"\d+", "0", str(text)).split()
    counts = {}
    for i in range(len(words) - n + 1):
        key = " ".join(words[i:i + n])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= times:
            return True
    return False


def citation_stats(df):
    precision, recall, invalid, citing = [], [], 0, 0
    for pred, ref in zip(df["prediction"], df["reference"]):
        p, r = cited_articles(pred), cited_articles(ref)
        if p:
            citing += 1
            precision.append(len(p & r) / len(p))
            invalid += any(a > GDPR_ARTICLES for a in p)
        if r:
            recall.append(len(p & r) / len(r))
    return {
        "citing": citing,
        "precision": float(np.mean(precision)) if precision else None,
        "recall": float(np.mean(recall)) if recall else None,
        "invalid_number": invalid,
    }


def permutation_test(diffs, n_perm, rng):
    """Two-sided paired sign-flip test of mean(diffs) == 0."""
    diffs = np.asarray(diffs, dtype=float)
    if len(diffs) == 0 or not diffs.any():
        return 1.0
    observed = abs(diffs.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    null = np.abs((signs * diffs).mean(axis=1))
    return float((np.sum(null >= observed - 1e-12) + 1) / (n_perm + 1))


def load_model(directory, model):
    ev = pd.read_csv(os.path.join(directory, f"eval_{model}.csv"), keep_default_na=False)
    row = {"model": model, "n": len(ev)}
    run_path = os.path.join(directory, f"eval_{model}.run.json")
    metrics = json.load(open(run_path)).get("metrics", {}) if os.path.exists(run_path) else {}
    row.update({k: metrics.get(k) for k in ("rougeL", "bleu", "bertscore_f1")})
    row["hit_limit"] = int(ev["hit_limit"].astype(str).str.lower().eq("true").sum())
    row["mean_tokens"] = float(ev["new_tokens"].astype(int).mean())
    row["looping"] = int(sum(is_looping(p) for p in ev["prediction"]))
    row.update(citation_stats(ev))
    judge_path = os.path.join(directory, f"judge_{model}.csv")
    judge = pd.read_csv(judge_path).set_index("id") if os.path.exists(judge_path) else None
    return row, judge


def fmt(value, digits=2):
    return "-" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def main(args):
    models = args.models or sorted(
        os.path.basename(p)[len("eval_"):-len(".csv")] for p in glob.glob(os.path.join(args.dir, "eval_*.csv"))
    )
    if args.baseline in models:
        models = [args.baseline] + [m for m in models if m != args.baseline]
    rows, judges = [], {}
    for m in models:
        row, judge = load_model(args.dir, m)
        rows.append(row)
        judges[m] = judge

    rng = np.random.default_rng(args.seed)
    base = judges.get(args.baseline)
    counts = ", ".join("{} {}".format(r["model"], r["n"]) for r in rows)
    lines = [f"Questions per model: {counts}", "",
             "| Model | ROUGE-L | BLEU | BERTScore F1 | Cut at limit | Looping | Mean tokens "
             "| Citing | Citation precision | Citation recall | Article number > 99 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['model']} | {fmt(r['rougeL'], 4)} | {fmt(r['bleu'], 4)} | {fmt(r['bertscore_f1'], 4)} "
            f"| {r['hit_limit']} | {r['looping']} | {r['mean_tokens']:.0f} | {r['citing']} "
            f"| {fmt(r['precision'])} | {fmt(r['recall'])} | {r['invalid_number']} |"
        )
    lines += ["", f"Judge means (1–5). In brackets: difference from {args.baseline} and paired "
              f"permutation p ({args.permutations:,} sign flips, uncorrected).", "",
              "| Model | n | " + " | ".join(LABELS[c] for c in CRITERIA) + " |",
              "|---|---|" + "---|" * len(CRITERIA)]
    results = {"models": rows, "judge": {}}
    for r in rows:
        m, judge = r["model"], judges[r["model"]]
        if judge is None:
            lines.append(f"| {m} | - |" + " - |" * len(CRITERIA))
            continue
        cells, stats = [], {}
        for c in CRITERIA:
            scores = judge[c].dropna()
            mean = scores.mean() if len(scores) else None
            cell = f"{fmt(mean)} (n={len(scores)})" if c == "article_accuracy" else fmt(mean)
            stats[c] = {"mean": None if mean is None else float(mean), "n": int(len(scores))}
            if base is not None and m != args.baseline:
                both = pd.concat([judge[c], base[c]], axis=1, join="inner").dropna()
                diffs = both.iloc[:, 0] - both.iloc[:, 1]
                p = permutation_test(diffs.values, args.permutations, rng)
                cell += f" ({diffs.mean():+.2f}, p={p:.3f})"
                stats[c].update({"diff": float(diffs.mean()), "p": p, "paired_n": int(len(diffs))})
            cells.append(cell)
        results["judge"][m] = stats
        lines.append(f"| {m} | {len(judge)} | " + " | ".join(cells) + " |")
    lines += ["", "Looping: some 6-word sequence (digits normalised) occurs 10 or more times. Citations: article numbers "
              "after 'Art.'/'Article(s)', paragraphs dropped; precision is over answers that cite, "
              "recall over references that cite. GDPR has 99 articles, so a higher number is "
              "invented (or from another law)."]
    text = "\n".join(lines)
    print(text)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text + "\n")
        with open(os.path.splitext(args.output)[0] + ".json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare evaluated models on the same questions")
    parser.add_argument("--dir", default="eval/heldout")
    parser.add_argument("--models", nargs="*", default=None, help="Default: every eval_<model>.csv in --dir")
    parser.add_argument("--baseline", default="base")
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None, help="Markdown file; a .json with the numbers is written next to it")
    main(parser.parse_args())
