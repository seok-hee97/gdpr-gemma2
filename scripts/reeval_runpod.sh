#!/usr/bin/env bash
# Re-evaluate the models on the held-out set (sims2k/GDPR_QA_instruct_eval_dataset, 63 questions)
# on a Runpod GPU pod. Run from anywhere inside the repository, after scripts/setup_runpod.sh:
#
#   export HF_TOKEN=...          # gemma-2-2b-it is gated; the token's account must have accepted its terms
#   export OPENAI_API_KEY=...    # optional: also run the GPT-4o judge on the pod
#   bash scripts/reeval_runpod.sh
#
# Running it again continues where it stopped (src.eval and src.judge resume with --resume
# and refuse to mix runs made with other settings).
#
# Options (environment variables):
#   MODELS="base sft-v1 dpo-v1 sft-v2"   models to evaluate (see MODEL_PATHS below)
#   PARALLEL=4                           evaluations running at once on the GPU (4-bit: ~3 GB each;
#                                        use 2 on an 8 GB card)
#   SMOKE=1                              2 questions per model into eval/heldout_smoke, to check the setup
#   SKIP_JUDGE=1                         generate and score only; run src.judge elsewhere
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

declare -A MODEL_PATHS=(
    [base]=base
    [sft-v1]=models/gemma-2b-gdpr-sft
    [dpo-v1]=models/gemma-2b-gdpr-dpo
    [sft-v2]=models/gemma-2b-gdpr-sft-v2
    [dpo-v3-selfplay]=models/gemma-2b-gdpr-dpo-v3-selfplay
    [dpo-v3-external]=models/gemma-2b-gdpr-dpo-v3-external
    # Retrained on 2026-12-15 or later with the fixes (scripts/retrain_runpod.sh)
    [sft-v2b]=models/gemma-2b-gdpr-sft-v2b
    [dpo-v3b-selfplay]=models/gemma-2b-gdpr-dpo-v3b-selfplay
    [dpo-v3b-external]=models/gemma-2b-gdpr-dpo-v3b-external
)
MODELS=${MODELS:-"base sft-v1 dpo-v1 sft-v2"}
PARALLEL=${PARALLEL:-4}
OUT=eval/heldout
EXTRA_ARGS=()
if [[ "${SMOKE:-0}" == 1 ]]; then
    OUT=eval/heldout_smoke
    EXTRA_ARGS=(--limit 2)
fi
mkdir -p "$OUT/logs"

has_secret() {  # set in the environment, or in .env
    [[ -n "${!1:-}" ]] || grep -q "^$1=." .env 2>/dev/null
}

# --- Checks ---------------------------------------------------------------
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "No NVIDIA GPU found."; exit 1; }
has_secret HF_TOKEN || { echo "Set HF_TOKEN (needed to download google/gemma-2-2b-it)."; exit 1; }
for m in $MODELS; do
    # Runs with another seed (retrain_runpod.sh, SEED=...) are found by their folder name
    if [[ -z "${MODEL_PATHS[$m]:-}" && -d "models/gemma-2b-gdpr-$m" ]]; then
        MODEL_PATHS[$m]="models/gemma-2b-gdpr-$m"
    fi
    path=${MODEL_PATHS[$m]:-}
    [[ -n "$path" ]] || { echo "Unknown model '$m'. Known: ${!MODEL_PATHS[*]}"; exit 1; }
    if [[ "$path" != base && ! -f "$path/adapter_model.safetensors" ]]; then
        echo "Missing $path/adapter_model.safetensors (copy the adapter to the pod first)."; exit 1
    fi
done

# --- Setup ----------------------------------------------------------------
if [[ -z "${VIRTUAL_ENV:-}" && -f /workspace/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /workspace/venv/bin/activate
fi
python -c "import transformers, trl, peft, evaluate" 2>/dev/null \
    || { echo "Libraries missing: run bash scripts/setup_runpod.sh first."; exit 1; }
# Download once, before parallel jobs would race for the same files
python -c "from src import config; config.ensure_base_model()"
python - <<'EOF'
import evaluate
from transformers import AutoModel, AutoTokenizer
from src import config
for name in ("rouge", "bleu", "bertscore"):
    evaluate.load(name)
AutoTokenizer.from_pretrained(config.BERT_SCORE_MODEL)
AutoModel.from_pretrained(config.BERT_SCORE_MODEL)
EOF

# --- Run jobs, at most $PARALLEL at a time --------------------------------
run_jobs() {  # run_jobs <stage> <function>; the function reads $m
    local stage=$1 fn=$2 failed=0 running=() alive p
    for m in $MODELS; do
        while :; do
            alive=()
            for p in ${running[@]+"${running[@]}"}; do
                if kill -0 "$p" 2>/dev/null; then alive+=("$p"); fi
            done
            running=(${alive[@]+"${alive[@]}"})
            (( ${#running[@]} < PARALLEL )) && break
            sleep 5
        done
        rm -f "$OUT/logs/${stage}_$m.rc"
        ( set +e; "$fn" > "$OUT/logs/${stage}_$m.log" 2>&1; echo $? > "$OUT/logs/${stage}_$m.rc" ) &
        running+=($!)
        echo "[$stage] $m started (log: $OUT/logs/${stage}_$m.log)"
    done
    wait
    for m in $MODELS; do
        if [[ "$(cat "$OUT/logs/${stage}_$m.rc" 2>/dev/null)" == 0 ]]; then
            echo "[$stage] $m done"
        else
            echo "[$stage] $m FAILED, see $OUT/logs/${stage}_$m.log"; failed=1
        fi
    done
    return $failed
}

eval_one() {
    local csv="$OUT/eval_$m.csv"
    local args=(--model_path "${MODEL_PATHS[$m]}" --output_csv "$csv")
    if [[ -f "$csv" ]]; then args+=(--resume); fi
    python -m src.eval "${args[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
}
judge_one() {
    local csv="$OUT/judge_$m.csv"
    local args=(--input_csv "$OUT/eval_$m.csv" --output_csv "$csv")
    if [[ -f "$csv" ]]; then args+=(--resume); fi
    python -m src.judge "${args[@]}"
}

status=0
run_jobs eval eval_one || status=1

if [[ "${SKIP_JUDGE:-0}" == 1 ]]; then
    echo "Skipping the judge (SKIP_JUDGE=1)."
elif ! has_secret OPENAI_API_KEY; then
    echo "OPENAI_API_KEY is not set: skipping the judge. Run src.judge where the key is available."
elif [[ $status == 0 ]]; then
    run_jobs judge judge_one || status=1
fi

# --- Summary --------------------------------------------------------------
python - "$OUT" $MODELS <<'EOF'
import json, os, sys
out, models = sys.argv[1], sys.argv[2:]
def load(path, key):
    if not os.path.exists(path):
        return None
    return json.load(open(path)).get(key)
print(f"\n{'model':<16}{'ROUGE-L':>9}{'BLEU':>8}{'BERT-F1':>9}{'cut':>6}"
      f"{'Correct':>9}{'Article':>13}{'Comply':>8}{'Clarity':>9}")
for m in models:
    e = load(f"{out}/eval_{m}.run.json", "metrics") or {}
    j = load(f"{out}/judge_{m}.run.json", "summary") or {}
    f = lambda v, w=9, d=4: f"{v:>{w}.{d}f}" if isinstance(v, (int, float)) else f"{'-':>{w}}"
    s = lambda k: (j.get(k) or {}).get("mean")
    art = j.get("article_accuracy") or {}
    art_txt = f"{art['mean']:.2f} (n={art['n']})" if art.get("mean") is not None else "-"
    print(f"{m:<16}{f(e.get('rougeL'))}{f(e.get('bleu'), 8)}{f(e.get('bertscore_f1'))}"
          f"{e.get('hit_limit', '-'):>6}{f(s('correctness'), 9, 2)}{art_txt:>13}"
          f"{f(s('compliance'), 8, 2)}{f(s('clarity'), 9, 2)}")
EOF
echo
echo "Results: $OUT/ (CSV per model, .run.json with settings and scores, logs/)."
echo "Copy them back before stopping the pod, e.g.: tar czf heldout.tgz $OUT && runpodctl send heldout.tgz"
exit $status
