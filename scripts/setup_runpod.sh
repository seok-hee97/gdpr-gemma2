#!/usr/bin/env bash
# Prepare a fresh Runpod pod (PyTorch image, Python 3.12) for evaluation and training.
#
#   bash scripts/setup_runpod.sh        # then: source /workspace/venv/bin/activate
#
# - Creates /workspace/venv on top of the image's CUDA torch (--system-site-packages).
#   The image's Python refuses system-wide pip installs (PEP 668).
# - Installs requirements.txt without torch (the image's CUDA build is used) and streamlit.
# - Downloads google/gemma-2-2b-it (needs HF_TOKEN in the environment or in .env) and the
#   scoring models, so parallel jobs do not race for them.
# Tested on 2026-12-15 with torch 2.8.0+cu128 and an RTX 3070.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
VENV=${VENV:-/workspace/venv}

if [[ ! -f "$VENV/bin/activate" ]]; then
    python -m venv --system-site-packages "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q -r <(grep -vE '^(torch|streamlit)[=<>]' requirements.txt)
python -c "import torch, transformers, trl, peft; print('torch', torch.__version__, '| transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__, '| GPU', torch.cuda.get_device_name(0))"

if [[ -z "${HF_TOKEN:-}" ]] && ! grep -q '^HF_TOKEN=.' .env 2>/dev/null; then
    echo "HF_TOKEN is not set: skipping the model downloads."; exit 0
fi
python -c "from src import config; config.ensure_base_model()"
python - <<'EOF'
import evaluate
from transformers import AutoModel, AutoTokenizer
from src import config
for name in ("rouge", "bleu", "bertscore"):
    evaluate.load(name)
AutoTokenizer.from_pretrained(config.BERT_SCORE_MODEL)
AutoModel.from_pretrained(config.BERT_SCORE_MODEL)
print("Base and scoring models are ready.")
EOF
echo "Done. Run: source $VENV/bin/activate"
