"""받은 mask 폴더가 팀 규칙을 지키는지 확인 (eval 전에 실행).

python -m eval.check_masks --method A --method B --method C --split val
python -m eval.check_masks --method A --method B --method C --method C_val --split test

검사: 파일 개수 / 누락 ID / PNG·8-bit grayscale(mode L)인지 / 이미지와 크기 일치 / 값이 0·255 뿐인지 /
빈 mask 비율 / _run.json 존재. --method 를 안 주면 eval.methods(A, B, C)만 본다. C_val은 따로 지정한다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common.config import base_arg_parser, config_from_args, mask_dir
from common.runmeta import read_json
from data.reasonseg import dataset_from_config


def check_method(cfg: dict, method: str, samples) -> list[str]:
    d = mask_dir(cfg, method)
    problems: list[str] = []
    if not d.is_dir():
        return [f"{d} 폴더가 없습니다"]
    expected = {s.image_id: s for s in samples}
    files = {p.stem: p for p in d.glob("*.png") if ".tmp" not in p.name}
    missing = sorted(set(expected) - set(files))
    extra = sorted(set(files) - set(expected))
    n_bad_size = n_bad_val = n_bad_fmt = n_empty = 0
    for iid, p in files.items():
        if iid not in expected:
            continue
        with Image.open(p) as im:
            if im.format != "PNG" or im.mode != "L":   # palette·16-bit PNG는 load_mask에서 값이 달라질 수 있다
                n_bad_fmt += 1
                continue
            arr = np.array(im)
        if arr.ndim != 2 or arr.dtype != np.uint8:
            n_bad_val += 1
            continue
        if arr.shape != expected[iid].size_hw:
            n_bad_size += 1
        if not set(np.unique(arr)).issubset({0, 255}):
            n_bad_val += 1
        if not (arr > 127).any():
            n_empty += 1
    print(f"[{method}] {d}")
    print(f"  files={len(files)}  expected={len(expected)}  missing={len(missing)}  extra={len(extra)}  "
          f"empty_masks={n_empty}")
    if missing:
        problems.append(f"누락 {len(missing)}개 (예: {missing[:3]})")
    if n_bad_size:
        problems.append(f"원본 이미지와 크기가 다른 mask {n_bad_size}개")
    if n_bad_fmt:
        problems.append(f"8-bit grayscale PNG(mode L)가 아닌 mask {n_bad_fmt}개")
    if n_bad_val:
        problems.append(f"grayscale 0/255 가 아닌 mask {n_bad_val}개")
    run = d / "_run.json"
    if run.exists():
        meta = read_json(run)
        print(f"  backend={meta.get('backend')}  model={meta.get('model_id')}  "
              f"rewrites_digest={str(meta.get('rewrites_digest'))[:12]}")
        if meta.get("backend") == "mock":
            problems.append("backend=mock 결과입니다 (실험 결과로 쓰면 안 됨)")
    else:
        problems.append("_run.json 이 없습니다")
    errs = d / "_errors.jsonl"
    if errs.exists():
        with open(errs, "r", encoding="utf-8") as f:
            n_errs = sum(1 for _ in f)
        problems.append(f"실패 기록 {n_errs}건: {errs}")
    for p in problems:
        print(f"  ! {p}")
    if not problems:
        print("  OK")
    return problems


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--method", action="append", default=None)
    args = ap.parse_args()
    cfg = config_from_args(args)
    samples = list(dataset_from_config(cfg))
    methods = args.method or cfg["eval"]["methods"]
    all_problems = {m: check_method(cfg, m, samples) for m in methods}
    sys.exit(1 if any(all_problems.values()) else 0)


if __name__ == "__main__":
    main()
