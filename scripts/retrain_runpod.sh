#!/usr/bin/env bash
# Retrain SFT v2 and both DPO v3 variants with the fixes found on 2026-12-15, then evaluate
# them on the held-out set. Run after scripts/setup_runpod.sh, on a pod with at least 24 GB of
# GPU memory (an 8 GB RTX 3070 runs out of memory for both SFT and DPO at max_length 2048):
#
#   bash scripts/retrain_runpod.sh
#
# Fixes compared with the earlier runs: the DPO reference is the SFT adapter (not Base); one
# <bos> per prompt and the inference prompt in every stage; self-play rejections up to 1,536
# tokens; identical DPO pairs are dropped; the SFT validation split is seeded.
# DPO over-trains within tens of steps, so it stops at STOP_AT and keeps a checkpoint every
# SAVE_STEPS. In the run of 2026-12-16 the chosen checkpoints were step 30 (external) and step 10
# (self-play). DPO_STEPS and SELFPLAY_STEPS only set the length of the learning-rate schedule.
# The checkpoint is chosen on 64 dev questions that no stage trains on (rule in src/dev_check.py),
# not by eval loss and not on the held-out questions.
#
# Stages; each is skipped when its output exists, so running the script again continues:
#   1. SFT v2b: data/gdpr_sft_combined.jsonl -> models/gemma-2b-gdpr-sft-v2b
#   2. Self-play rejections from SFT v2b on the 316 HF questions -> data/gdpr_selfplay_dpo_v3.jsonl
#   3. DPO v3b-selfplay (stage 2 data): checkpoints in models/...-selfplay-run, dev answers in
#      eval/dev_dpo-v3b-selfplay, chosen checkpoint in models/...-selfplay
#   4. DPO v3b-external (data/gdpr_targeted_dpo.jsonl): the same with "external"
#   5. Held-out evaluation of the new models (scripts/reeval_runpod.sh)
#
# Choosing a checkpoint needs judge scores when several qualify. The script then prints the
# src.judge commands and goes on. Run them where OPENAI_API_KEY is (copy eval/dev_* there and back),
# then run this script again: it selects the checkpoint and evaluates it.
#
# Options (environment variables): STAGES="1 2 3 4 5", REJECTION_BATCH=16, DPO_STEPS=300,
#   SELFPLAY_STEPS=200, STOP_AT=50, SAVE_STEPS=10, DEV_BATCH=32, PARALLEL (see reeval_runpod.sh)
#   SEED=42: training seed. Any other value repeats the whole training under names ending in
#   -seed<N>, next to the first run; the data split and the dev questions stay the same.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
if [[ -z "${VIRTUAL_ENV:-}" && -f /workspace/venv/bin/activate ]]; then
    # shellcheck disable=SC1091
    source /workspace/venv/bin/activate
fi
python -c "import transformers, trl, peft" 2>/dev/null || { echo "Run bash scripts/setup_runpod.sh first."; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1  # check_first_loss reads the log while training runs

STAGES=${STAGES:-"1 2 3 4 5"}
LOG=log/retrain
DEV=data/gdpr_dev.jsonl
SAVE_STEPS=${SAVE_STEPS:-10}
STOP_AT=${STOP_AT:-50}
SEED=${SEED:-42}
TAG=""
if [[ $SEED != 42 ]]; then TAG="-seed$SEED"; fi
SFT=models/gemma-2b-gdpr-sft-v2b$TAG
SELFPLAY_DATA=data/gdpr_selfplay_dpo_v3$TAG.jsonl
DPO_SELFPLAY=models/gemma-2b-gdpr-dpo-v3b-selfplay$TAG
DPO_EXTERNAL=models/gemma-2b-gdpr-dpo-v3b-external$TAG
mkdir -p "$LOG"

want() { [[ " $STAGES " == *" $1 "* ]]; }
note() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG/stages.log"; }

mem_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if (( mem_mib < 20000 )); then
    echo "The GPU has ${mem_mib} MiB; SFT and DPO need at least 24 GB."; exit 1
fi
python -m src.download_data  # leaves existing files alone
note "start: stages [$STAGES], seed $SEED, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), GPU $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

check_first_loss() {  # stop the run if the first logged DPO loss is not ~0.693
    local log=$1 pid=$2 loss=""
    for _ in $(seq 1 720); do  # up to an hour
        loss=$(grep -oE "'loss': [0-9.]+" "$log" | head -1 | awk '{print $2}' || true)
        [[ -n $loss ]] && break
        kill -0 "$pid" 2>/dev/null || return 0  # already ended; wait reports how
        sleep 5
    done
    if [[ -z $loss ]]; then note "no loss logged within an hour; not checked"; return 0; fi
    if python -c "import sys; sys.exit(0 if 0.6 < float(sys.argv[1]) < 0.75 else 1)" "$loss"; then
        note "first logged loss $loss (expected about 0.69 with the SFT reference): OK"
    else
        note "first logged loss $loss is far from 0.69, so the reference is not the SFT adapter; stopping"
        kill "$pid" 2>/dev/null || true
        wait "$pid" || true
        exit 1
    fi
}

run_dpo() {  # run_dpo <name> <dataset> <output_dir> <steps>
    local name=$1 data=$2 out=$3 steps=$4 run=$3-run log="$LOG/$1.log" dev=eval/dev_$1 args=() rc=0
    if [[ -f $out/adapter_model.safetensors ]]; then note "$name: $out exists, skipped"; return; fi
    [[ -f $SFT/adapter_model.safetensors && -f $data ]] || { echo "$name needs $SFT and $data"; exit 1; }
    if [[ ! -f $run/adapter_model.safetensors ]]; then
        if compgen -G "$run/checkpoint-*" >/dev/null; then args+=(--resume); fi
        note "$name: start ${args[*]:-}"
        python -m src.dpo_train --sft_model_path "$SFT" --dataset_path "$data" --output_dir "$run" \
            --beta 0.1 --loss_type sigmoid --seed "$SEED" --max_steps "$steps" --stop_at "$STOP_AT" \
            --save_steps "$SAVE_STEPS" --save_total_limit 0 --exclude_path "$DEV" ${args[@]+"${args[@]}"} >> "$log" 2>&1 &
        local pid=$!
        if [[ ${#args[@]} == 0 ]]; then check_first_loss "$log" "$pid"; fi
        wait "$pid"
        note "$name: trained"
    fi
    if [[ ! -f $dev/dev_check.json ]]; then
        python -m src.dev_check run --dev "$DEV" --adapters "$SFT" "$run"/checkpoint-* \
            --output_dir "$dev" --batch_size "${DEV_BATCH:-32}" > "$LOG/$name-dev.log" 2>&1
        note "$name: dev questions answered"
    fi
    python -m src.dev_check select --dev_dir "$dev" --copy_selected_to "$out" \
        > "$LOG/$name-select.log" 2>&1 || rc=$?
    case $rc in
        0) note "$name: $(grep '^SELECTED' "$LOG/$name-select.log")" ;;
        3) note "$name: no checkpoint chosen yet"; cat "$LOG/$name-select.log" ;;
        *) cat "$LOG/$name-select.log"; exit "$rc" ;;
    esac
}

[[ -f $DEV ]] || python -m src.dev_check make --sft_data data/gdpr_sft_combined.jsonl --output "$DEV"

if want 1; then
    if [[ -f $SFT/adapter_model.safetensors ]]; then
        note "1 SFT: $SFT exists, skipped"
    else
        # sft_train has no resume: an unfinished run starts over, the old folder is kept aside
        if [[ -d $SFT ]]; then mv "$SFT" "$SFT.unfinished.$(date +%s)"; fi
        note "1 SFT: start"
        python -m src.sft_train --local_path data/gdpr_sft_combined.jsonl --output_dir "$SFT" \
            --seed "$SEED" > "$LOG/sft-v2b$TAG.log" 2>&1
        note "1 SFT: done"
    fi
fi

if want 2; then
    if [[ -f $SELFPLAY_DATA ]]; then
        note "2 rejections: $SELFPLAY_DATA exists, skipped"
    else
        [[ -f $SFT/adapter_model.safetensors ]] || { echo "Stage 2 needs $SFT"; exit 1; }
        note "2 rejections: start"
        python -m src.generate_rejections --sft_model_path "$SFT" --output_path "$SELFPLAY_DATA.partial" \
            --batch_size "${REJECTION_BATCH:-16}" --seed "$SEED" > "$LOG/rejections$TAG.log" 2>&1
        mv "$SELFPLAY_DATA.partial" "$SELFPLAY_DATA"
        note "2 rejections: done"
    fi
fi

if want 3; then run_dpo "dpo-v3b-selfplay$TAG" "$SELFPLAY_DATA" "$DPO_SELFPLAY" "${SELFPLAY_STEPS:-200}"; fi
if want 4; then run_dpo "dpo-v3b-external$TAG" data/gdpr_targeted_dpo.jsonl "$DPO_EXTERNAL" "${DPO_STEPS:-300}"; fi

if want 5; then
    models=""
    for m in "sft-v2b$TAG" "dpo-v3b-selfplay$TAG" "dpo-v3b-external$TAG"; do
        if [[ -f models/gemma-2b-gdpr-$m/adapter_model.safetensors ]]; then
            models+=" $m"
        else
            note "5 evaluation: $m is not ready, left out; run the script again when it is"
        fi
    done
    [[ -n $models ]] || { echo "No retrained model to evaluate."; exit 1; }
    note "5 evaluation: start:$models"
    MODELS="${models# }" bash scripts/reeval_runpod.sh 2>&1 | tee -a "$LOG/eval.log"
    note "5 evaluation: done"
fi
note "finished"
