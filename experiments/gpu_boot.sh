#!/bin/bash
# Pod entrypoint: check the GPU, set up once, then hand over to the queue worker.
# Usage on a fresh GPU pod:  curl -sL <raw url of this file> | bash
set -x
export VCON_IDLE_MIN=${VCON_IDLE_MIN:-15} VCON_MAX_HOURS=${VCON_MAX_HOURS:-5}
# fail fast: a host with a broken driver must not bill a single idle minute
if ! python -c "import torch; assert torch.cuda.is_available(); torch.zeros(1).cuda(); print(torch.cuda.get_device_name(0))"; then
  echo "CUDA unusable on this host: removing pod"
  runpodctl remove pod "$RUNPOD_POD_ID"
  exit 1
fi
BRANCH=${VCON_BRANCH:-feat/baselines}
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
exec python experiments/gpu_worker.py
