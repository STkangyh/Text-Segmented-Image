#!/usr/bin/env bash
# 팀원2: 실제 SD 1.5 로 5장 → masks/C, heatmaps/C
# 사용: bash scripts/smoke_member2.sh daam   |   bash scripts/smoke_member2.sh hook
source "$(dirname "$0")/_smoke_common.sh"
BACKEND=${1:-daam}
python -m diffusion.check_env || true
if [ ! -f "$OUT/$SPLIT/rewrites.json" ]; then
  if [ -f "outputs/$SPLIT/rewrites.json" ]; then
    mkdir -p "$OUT/$SPLIT" && cp "outputs/$SPLIT/rewrites.json" "$OUT/$SPLIT/rewrites.json"
    echo "[smoke] 팀원1의 outputs/$SPLIT/rewrites.json 사용"
  else
    echo "[smoke] rewrites.json 없음 → mock rewrite로 임시 생성 (noun phrase 품질은 의미 없음)"
    python -m rewrite.run "${COMMON[@]}" --set rewrite.backend=mock --overwrite
  fi
fi
python -m diffusion.run "${COMMON[@]}" --set "diffusion.backend=$BACKEND" --overwrite --force
python -m eval.check_masks "${COMMON[@]}" --method C
python -m eval.evaluate "${COMMON[@]}" --method C --no-plots
echo "[smoke] OK — $OUT/$SPLIT/heatmaps/C/ 의 heatmap이 물체 위치와 맞는지 눈으로 확인할 것"
