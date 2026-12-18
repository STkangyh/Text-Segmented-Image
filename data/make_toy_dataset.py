"""ReasonSeg와 같은 파일 형식의 가짜 데이터셋 생성 (코드 동작 확인용, 모델 성능과 무관).

python -m data.make_toy_dataset --out datasets/toy --n 6
→ datasets/toy/{val,test}/toy_XXX.jpg + toy_XXX.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# query 유형 자동 라벨 테스트도 겸하도록 유형별 예시를 섞는다
QUERIES = [
    ("the red object on the left side of the picture", False),
    ("What could be used to hold water in this scene?", True),
    ("the shape that is not blue", False),
    ("the part of the shape closest to the top", False),
    ("Something people usually sit on when they are tired.", True),
    ("the red box", False),
]
COLORS = [(220, 40, 40), (40, 160, 60), (40, 70, 220), (230, 180, 30)]


def make_one(rng: np.random.Generator, idx: int, h: int = 240, w: int = 320):
    img = Image.new("RGB", (w, h), tuple(int(c) for c in rng.integers(150, 230, size=3)))
    draw = ImageDraw.Draw(img)
    shapes = []
    # target polygon
    x0, y0 = int(rng.integers(10, w // 2)), int(rng.integers(10, h // 2))
    x1, y1 = x0 + int(rng.integers(40, w // 2 - 10)), y0 + int(rng.integers(40, h // 2 - 10))
    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    draw.polygon([tuple(p) for p in pts], fill=COLORS[idx % len(COLORS)])
    shapes.append({"label": "target", "points": pts, "shape_type": "polygon"})
    # 짝수 번째 이미지에는 ignore 영역도 추가 (평가에서 제외되는지 테스트)
    if idx % 2 == 0:
        ix, iy = min(x1 + 5, w - 30), min(y1 + 5, h - 30)
        ipts = [[ix, iy], [ix + 25, iy], [ix + 25, iy + 25], [ix, iy + 25]]
        draw.polygon([tuple(p) for p in ipts], fill=(90, 90, 90))
        shapes.append({"label": "ignore", "points": ipts, "shape_type": "polygon"})
    q, is_sent = QUERIES[idx % len(QUERIES)]
    anno = {"text": [q, q + " (alt)"], "is_sentence": is_sent, "shapes": shapes}
    return img, anno


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets/toy")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    for split in args.splits:
        d = Path(args.out) / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(args.n):
            img, anno = make_one(rng, i)
            img.save(d / f"toy_{i:03d}.jpg", quality=95)
            (d / f"toy_{i:03d}.json").write_text(json.dumps(anno, indent=1), encoding="utf-8")
    print(f"toy dataset → {Path(args.out).resolve()} ({args.n} images × {args.splits})")


if __name__ == "__main__":
    main()
