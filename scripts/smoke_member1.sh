#!/usr/bin/env bash
# 팀원1: 실제 Qwen2.5-VL + SAM 3 으로 5장 → rewrites.json, masks/A, masks/B
# 사용: bash scripts/smoke_member1.sh            (SAM3_BACKEND=hf bash ... 로 transformers backend)
source "$(dirname "$0")/_smoke_common.sh"
SAM3_BACKEND=${SAM3_BACKEND:-official}
python -m rewrite.run "${COMMON[@]}" --overwrite
python -m sam3_seg.run --method A "${COMMON[@]}" --set "sam3.backend=$SAM3_BACKEND" --overwrite --force
python -m sam3_seg.run --method B "${COMMON[@]}" --set "sam3.backend=$SAM3_BACKEND" --overwrite --force
python -m eval.check_masks "${COMMON[@]}" --method A --method B
python -m eval.evaluate "${COMMON[@]}" --method A --method B --no-plots
echo "[smoke] OK — $OUT/$SPLIT/ 에서 rewrites.json 과 mask를 눈으로도 확인할 것"
