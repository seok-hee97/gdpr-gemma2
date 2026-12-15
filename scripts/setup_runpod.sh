#!/usr/bin/env bash
# Prepare a fresh Runpod pod (PyTorch image, Python 3.12) for evaluation and training.
#
#   bash scripts/setup_runpod.sh        # then: source /workspace/venv/bin/activate
#
# - Creates /workspace/venv on top of the image's CUDA torch (--system-site-packages).
#   The image's Python refuses system-wide pip installs (PEP 668).
# - Installs the versions in requirements.txt, except: sentencepiece>=0.2 (0.1.99 has no
#   Python 3.12 wheel), numpy<2 and pyarrow<17 (datasets 2.19), and no streamlit.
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
pip install -q \
    "transformers==4.43.0" "datasets==2.19.1" "trl==0.8.6" "peft==0.11.1" "bitsandbytes>=0.42.0" \
    "accelerate==0.30.1" "huggingface_hub==0.23.2" "python-dotenv==1.2.2" "rich==14.3.3" \
    "evaluate==0.4.6" "rouge_score==0.1.2" "absl-py==2.4.0" "nltk==3.9.4" "bert_score==0.3.13" \
    "openai==2.30.0" "pandas>=2.0.0" "tqdm>=4.66.0" "sentencepiece>=0.2" "numpy<2" "pyarrow<17"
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
