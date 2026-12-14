#!/bin/bash
# Pod entrypoint: set up once, then hand over to the queue worker.
# Usage on a fresh GPU pod:  curl -sL <raw url of this file> | bash
set -x
BRANCH=${VCON_BRANCH:-exp/gain}
cd /root
git clone -q -b "$BRANCH" https://github.com/AdarshJ173/verified-consolidation.git vc
cd vc
pip install -q "transformers>=4.51" "peft>=0.13" accelerate numpy huggingface_hub
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"]:
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt"])
PY
nvidia-smi
python -m http.server 8000 --directory /root/vc > /dev/null 2>&1 &
exec python experiments/gpu_worker.py
