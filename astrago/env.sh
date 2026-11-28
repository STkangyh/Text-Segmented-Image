# Astrago 워크로드 터미널을 열 때마다 한 번:  source /data/reasonseg/Text-Segmented-Image/astrago/env.sh
# 모델 캐시, venv, 결과가 전부 데이터셋 경로(WS) 아래에 쌓이게 한다. 컨테이너의 다른 곳은 워크로드를 지우면 사라진다.
#   WS=/data/<다른 mount> source .../env.sh    # Mount Path가 다르면
#   NCPU=8 source .../env.sh                   # 워크로드에 할당한 CPU core 수가 다르면

export WS="${WS:-/data/reasonseg}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export REPO

export HF_HOME="${HF_HOME:-$WS/hf_cache}"          # Qwen 16 GB + SAM 3 + SD 1.5 를 한 번만 받기
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WS/.cache/uv}"
export UV_LINK_MODE=copy
export VENV_DIR="${VENV_DIR:-$WS/venvs}"
[ -d "$WS" ] && mkdir -p "$WS/logs"                # tee -a $WS/logs/... 용

# CPU가 256 core로 보여도 할당은 16 core: thread를 안 줄이면 경합으로 크게 느려진다
NCPU="${NCPU:-16}"
export OMP_NUM_THREADS="$NCPU" MKL_NUM_THREADS="$NCPU" OPENBLAS_NUM_THREADS="$NCPU"
export TOKENIZERS_PARALLELISM=false
export LANG=C.UTF-8 LC_ALL=C.UTF-8

# 환경 전환: use_env base (팀원1·3, 이미지 기본 python) | use_env hook | use_env daam (팀원2)
use_env() {
  if [ -n "${VIRTUAL_ENV:-}" ] && command -v deactivate >/dev/null 2>&1; then deactivate; fi
  case "$1" in
    base) ;;
    hook|daam)
      if [ ! -f "$VENV_DIR/$1/bin/activate" ]; then
        echo "venv 없음: bash astrago/setup_venv.sh $1 먼저"; return 1
      fi
      . "$VENV_DIR/$1/bin/activate" ;;
    *) echo "사용법: use_env base|hook|daam"; return 2 ;;
  esac
  echo "python: $(command -v python)"
}

cd "$REPO" || return
echo "WS=$WS  REPO=$REPO  HF_HOME=$HF_HOME  threads=$NCPU"
