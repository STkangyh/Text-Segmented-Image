"""ReasonSeg 데이터 확인: 이미지 수, query 예시, GT 면적 통계.

python -m data.check_data --split val [--save-gt]   # --save-gt: GT를 masks/GT/ 에 PNG로 저장 (눈으로 확인용)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.config import base_arg_parser, config_from_args, mask_dir
from common.mask_io import save_mask
from data.reasonseg import IGNORE, dataset_from_config


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--save-gt", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    ds = dataset_from_config(cfg)
    print(f"split={ds.split}  images={len(ds)}  root={ds.split_dir}")
    fg_ratio, n_ignore, n_sent = [], 0, 0
    for i, s in enumerate(ds):
        gt = s.load_gt()
        fg_ratio.append(float((gt == 1).mean()))
        n_ignore += int((gt == IGNORE).any())
        n_sent += int(s.is_sentence)
        if i < 5:
            print(f"  [{s.image_id}] {s.size_hw}  sentence={s.is_sentence}  q={s.query!r}")
        if args.save_gt:
            save_mask(Path(mask_dir(cfg, "GT")) / f"{s.image_id}.png", gt == 1)
    if fg_ratio:
        r = np.array(fg_ratio)
        print(f"물체 면적 비율: mean={r.mean():.3f} median={np.median(r):.3f} min={r.min():.4f} max={r.max():.3f}")
        print(f"ignore 영역 있는 이미지: {n_ignore}  /  long(sentence) query: {n_sent}")


if __name__ == "__main__":
    main()
