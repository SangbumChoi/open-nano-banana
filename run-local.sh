#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python -r backend/requirements-macos.txt
if [ ! -x .venv-vlm/bin/python ]; then
  uv venv --python 3.12 .venv-vlm
fi
uv pip install --python .venv-vlm/bin/python "mlx-vlm==0.8.4" "transformers>=5.6,<6"
uv pip install --python .venv/bin/python --no-deps 'depth-anything-3 @ git+https://github.com/ByteDance-Seed/depth-anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
.venv/bin/python scripts/prepare_da3_macos.py
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo 'App: http://127.0.0.1:8000 | VLM routing: http://127.0.0.1:8000/compare.html'
exec .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
