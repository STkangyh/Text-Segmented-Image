# smoke test 공통 설정 (source 해서 사용). 결과는 outputs_smoke/ 에 쌓여 본 실험과 섞이지 않는다.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SPLIT=${SPLIT:-val}
OUT=${OUT:-outputs_smoke}
N=${N:-5}
if [ -d "datasets/ReasonSeg/$SPLIT" ]; then
  DATA=datasets/ReasonSeg
else
  echo "[smoke] datasets/ReasonSeg/$SPLIT 없음 → toy dataset 사용"
  python -m data.make_toy_dataset --out datasets/toy --n "$N" >/dev/null
  DATA=datasets/toy
fi
COMMON=(--split "$SPLIT" --limit "$N" --output-root "$OUT" --set "paths.data_root=$DATA")
echo "[smoke] data=$DATA split=$SPLIT n=$N out=$OUT"
