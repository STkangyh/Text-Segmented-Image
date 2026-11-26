"""이미지 단위 실행 루프 (A/B/C 공통).

- 결과는 이미지 하나 끝날 때마다 바로 저장 → Colab 세션이 끊겨도 진행분 보존
- 재실행 시 이미 mask가 있는 이미지는 건너뜀 (--overwrite 로 무시 가능)
- 한 이미지에서 에러가 나도 전체를 멈추지 않고 _errors.jsonl 에 기록 후 계속
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from common.mask_io import save_mask
from data.reasonseg import Sample

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **_):
        return x


def run_per_image(
    samples: Iterable[Sample],
    out_dir: str | Path,
    predict: Callable[[Sample], np.ndarray],
    overwrite: bool = False,
    desc: str = "",
) -> dict:
    """predict(sample) -> bool mask(H, W) 를 이미지마다 호출하고 PNG로 저장."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    err_path = out_dir / "_errors.jsonl"
    samples = list(samples)
    stats = {"total": len(samples), "done": 0, "skipped": 0, "failed": 0}
    t0 = time.time()
    for s in tqdm(samples, desc=desc):
        out_path = out_dir / f"{s.image_id}.png"
        if out_path.exists() and not overwrite:
            stats["skipped"] += 1
            continue
        try:
            mask = predict(s)
            h, w = s.size_hw
            if mask.shape != (h, w):
                raise ValueError(f"mask shape {mask.shape} != image (H,W) {(h, w)}")
            save_mask(out_path, mask)
            stats["done"] += 1
        except KeyboardInterrupt:
            raise
        except Exception as e:  # 한 장 실패로 전체를 멈추지 않는다
            stats["failed"] += 1
            with open(err_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"image_id": s.image_id, "error": repr(e),
                                    "traceback": traceback.format_exc()}, ensure_ascii=False) + "\n")
            print(f"[warn] {s.image_id}: {e!r}")
    stats["seconds"] = round(time.time() - t0, 1)
    print(f"[{desc}] {stats}")
    if stats["failed"]:
        print(f"  실패 목록: {err_path}")
    return stats
