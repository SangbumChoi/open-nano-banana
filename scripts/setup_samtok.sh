#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ] || [ ! -x .venv-vlm/bin/python ]; then
  echo 'Prepare the two runtime environments with run-local.sh first.' >&2
  exit 1
fi
mkdir -p models
if [ ! -d models/samtok-v2-source/.git ]; then
  git clone https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2.git models/samtok-v2-source
fi
git -C models/samtok-v2-source checkout 528cbbbd011f6a9b6d416e83bcf3c26ea38f88e7
git -C models/samtok-v2-source submodule update --init --depth 1 third_parts/sam2
uv pip install --python .venv-vlm/bin/python "torch>=2.6" torchvision
uv pip install --python .venv/bin/python hydra-core iopath
uv pip install --python .venv/bin/python --no-deps -e models/samtok-v2-source
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
.venv-vlm/bin/python scripts/prepare_samtok.py "$@"
