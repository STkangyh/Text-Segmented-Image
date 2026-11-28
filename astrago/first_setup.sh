#!/usr/bin/env bash
# 워크스페이스에서 처음 한 번: 데이터 받기 + 테스트 + 팀원2 venv. tmux 안에서 실행한다.
#   bash astrago/first_setup.sh 2>&1 | tee -a $WS/logs/first_setup.log
# 다시 실행하면 끝난 단계(풀린 split, 만든 venv)는 건너뛴다.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
. astrago/env.sh
mkdir -p "$WS/logs"
log() { echo; echo "[$(date '+%H:%M:%S')] ===== $* ====="; }

log "1/4 ReasonSeg val, test"
bash astrago/get_reasonseg.sh val test

log "2/4 pytest (이미지 기본 python)"
python -m pytest -q -p no:cacheprovider

log "3/4 daam venv"
if ! bash astrago/setup_venv.sh daam; then
  echo "[warn] daam venv 실패. 팀원2는 hook backend를 쓴다 (diffusion.backend=hook)."
fi

log "4/4 hook venv"
bash astrago/setup_venv.sh hook
"$VENV_DIR/hook/bin/python" -m pytest -q -p no:cacheprovider

log "끝. 다음: tmux에서 bash scripts/smoke_member1.sh (astrago/README.md 4번)"
