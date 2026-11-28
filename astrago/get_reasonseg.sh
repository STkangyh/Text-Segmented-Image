#!/usr/bin/env bash
# ReasonSeg를 워크로드 안에서 LISA Google Drive에서 직접 받아 datasets/ReasonSeg/{split}/ 로 푼다.
#   bash astrago/get_reasonseg.sh              # val, test
#   bash astrago/get_reasonseg.sh val          # 일부만
#   DRY_RUN=1 bash astrago/get_reasonseg.sh    # 받을 목록만
# 같은 명령을 다시 실행하면 이미 풀린 split은 건너뛰고, 받다 만 zip은 이어서 받는다.
# Google Drive 다운로드 한도에 걸리면: zip을 Astrago 웹 UI로 $ZIP_DIR 에 올리고 다시 실행 (파일당 2 GB 한도 안쪽).
set -euo pipefail
cd "$(dirname "$0")/.."            # repo 루트

WS="${WS:-/data/reasonseg}"
ZIP_DIR="${ZIP_DIR:-$WS/_zips}"
OUT="${OUT:-datasets/ReasonSeg}"
DRY_RUN="${DRY_RUN:-0}"
SPLITS=("$@")
[ ${#SPLITS[@]} -eq 0 ] && SPLITS=(val test)

# LISA README의 Drive 폴더 125mewyg5Ao6tZ3ZdJ-1-E3n04LGVELqy 안의 파일 ID (gdown --json 으로 확인, 2026-11-28)
drive_id() { case "$1" in
  val) echo 167eq2ZW7rdbJ1OeB91fM7rFe0CTrLBM9 ;;    # 264 MB
  test) echo 19tEesGASFtNeoIsLV7c8tGU5QXyyNvz_ ;;   # 1.12 GB
  train) echo 1lM_UVh2WnUHX11uPeh49_4aiRYJ9L3Cx ;;  # 500 MB (평가에는 안 씀)
  *) return 1 ;; esac; }
expected() { case "$1" in val) echo 200 ;; test) echo 779 ;; train) echo 239 ;; esac; }

log() { echo "[$(date '+%H:%M:%S')] $*"; }
count_json() { [ -d "$1" ] || { echo 0; return; }; find "$1" -maxdepth 1 -name '*.json' | wc -l | tr -d ' '; }

log "ZIP_DIR=$ZIP_DIR  OUT=$OUT  splits=${SPLITS[*]}  DRY_RUN=$DRY_RUN"
for s in "${SPLITS[@]}"; do
  id=$(drive_id "$s") || { echo "알 수 없는 split: $s (val, test, train 중에서)"; exit 2; }
  n=$(count_json "$OUT/$s")
  if [ "$n" -ge "$(expected "$s")" ]; then log "$s: 이미 풀려 있음 ($n쌍), 건너뜀"; continue; fi
  zip="$ZIP_DIR/$s.zip"
  if [ "$DRY_RUN" = 1 ]; then log "$s: https://drive.google.com/uc?id=$id → $zip"; continue; fi
  mkdir -p "$ZIP_DIR"
  if [ -f "$zip" ] && unzip -tq "$zip" >/dev/null 2>&1; then
    log "$s: zip 이미 있음 ($(du -h "$zip" | cut -f1)), 압축 해제로 넘어감"
  else
    log "$s: Google Drive에서 받기 (끊기면 다시 실행하면 이어 받음)"
    if ! gdown --continue --retries 5 --timeout 120 -O "$zip" "$id"; then
      log "$s: 다운로드 실패. Drive 한도일 수 있습니다. 브라우저로 받은 $s.zip을 웹 UI로 $ZIP_DIR 에 올리고 다시 실행하세요."
      exit 1
    fi
    unzip -tq "$zip" >/dev/null || { log "$s: zip이 깨졌습니다. 지우고 다시 실행: rm $zip"; exit 1; }
  fi
  python -m data.prepare_reasonseg --zips "$zip" --out "$OUT"
  python -m data.check_data --split "$s" --set "paths.data_root=$OUT"
done
log "끝"
