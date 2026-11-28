#!/usr/bin/env bash
# 팀원2(diffusion)용 venv를 데이터셋 경로 아래에 만든다. 워크로드를 지워도 남으므로 처음 한 번만.
#   bash astrago/setup_venv.sh hook    # 이미지의 torch 2.10을 같이 쓰고 diffusers 0.32.2 등만 venv에 (약 1 GB)
#   bash astrago/setup_venv.sh daam    # Python 3.10 + torch 2.1.2 cu121 + DAAM 0.2.0 고정 버전 (약 6 GB)
#   FORCE=1 bash astrago/setup_venv.sh daam    # 지우고 다시
# 이미지 기본 python(팀원1·3)은 transformers 5.9.0이라 DAAM(4.30.2)이나 hook(4.48.3)과 같이 둘 수 없다.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
. astrago/env.sh >/dev/null

name="${1:-}"
dest="$VENV_DIR/$name"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"

case "$name" in hook|daam) ;; *) echo "사용법: bash astrago/setup_venv.sh hook|daam"; exit 2 ;; esac

if [ -f "$dest/.setup_done" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "$name: 이미 있음 ($dest). 다시 만들려면 FORCE=1"; exit 0
fi
rm -rf "$dest"
mkdir -p "$VENV_DIR"

if [ "$name" = hook ]; then
  # --system-site-packages: 이미지의 torch/torchvision(2.10, cu128)을 그대로 쓴다.
  # uv는 시스템 패키지를 "이미 설치됨"으로 보지 않고 최신 torch(CUDA 13)를 venv에 또 깐다 → 여기서는 pip를 쓴다.
  uv venv --seed --system-site-packages --python "$(command -v python3)" "$dest"   # --seed: venv 안에 pip
  "$dest/bin/pip" install -c /opt/tsi/constraints.txt -r requirements/member2-diffusion-hook.txt
else
  # DAAM 0.2.0 → transformers 4.30.2 → tokenizers<0.14 는 Python 3.12 wheel이 없어서 3.10을 따로 받는다
  uv venv --python 3.10 "$dest"
  # 한 번에 resolve해야 torch가 2.1.2로 남는다 (두 번 나누면 accelerate 때문에 최신 torch로 올라감)
  uv pip install --python "$dest/bin/python" --extra-index-url "$TORCH_INDEX" \
    torch==2.1.2 torchvision==0.16.2 -r requirements/member2-diffusion-daam.txt
fi

"$dest/bin/python" -m diffusion.check_env || true
touch "$dest/.setup_done"
echo "$name: 완료 → use_env $name (source astrago/env.sh 후)"
