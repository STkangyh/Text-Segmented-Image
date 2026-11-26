#!/usr/bin/env bash
# 팀원3: GPU 없이 mock backend로 A/B/C 를 만들고 eval 전 과정을 돌린다.
source "$(dirname "$0")/_smoke_common.sh"
python -m rewrite.run "${COMMON[@]}" --set rewrite.backend=mock --overwrite
python -m sam3_seg.run --method A "${COMMON[@]}" --set sam3.backend=mock --overwrite --force
python -m sam3_seg.run --method B "${COMMON[@]}" --set sam3.backend=mock --overwrite --force
python -m diffusion.run "${COMMON[@]}" --set diffusion.backend=mock --overwrite --force
python -m eval.label_queries "${COMMON[@]}"
python -m eval.check_masks "${COMMON[@]}" || echo "[smoke] (mock 결과라 경고가 나오는 것이 정상)"
python -m eval.evaluate "${COMMON[@]}"
