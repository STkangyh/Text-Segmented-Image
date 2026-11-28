"""ReasonSeg 정성 분석 그림을 이미지별로 저장한다.

best/worst는 존재하는 방법의 평균 IoU, b_gt_c/c_gt_b는 양의 IoU 차이 순이다.
all_fail은 A, B, C 모두 IoU가 0.5 미만인 사례를 평균 IoU 오름차순으로 고른다.
"""
from __future__ import annotations

import csv
import random
import textwrap
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from common.config import base_arg_parser, config_from_args, mask_dir
from common.mask_io import load_heatmap, load_mask
from common.runmeta import load_rewrites
from data.reasonseg import dataset_from_config
from eval.evaluate import check_rewrites_consistency, load_run_meta
from eval.metrics import IGNORE, intersect_union, per_image_iou

METHODS = ("A", "B", "C")
PICKS = ("worst", "best", "b_gt_c", "c_gt_b", "all_fail", "random")


def available(path):
    if path.is_file():
        return True
    print(f"[경고] {path} 파일을 건너뜁니다")
    return False


def read_rows(path):
    if not available(path):
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select(scores, pick, k, seed):
    ids = sorted(scores)
    if pick == "random":
        return random.Random(seed).sample(ids, min(k, len(ids)))
    ranks = {}
    for image_id in ids:
        values = scores[image_id]
        if pick in ("b_gt_c", "c_gt_b"):
            if "B" in values and "C" in values:
                gap = values["B"] - values["C"]
                advantage = gap if pick == "b_gt_c" else -gap
                if advantage > 0:
                    ranks[image_id] = -advantage
        elif values:
            if pick == "all_fail" and (len(values) != 3 or max(values.values()) >= 0.5):
                continue
            avg = mean(values.values())
            ranks[image_id] = -avg if pick == "best" else avg
    return sorted(ranks, key=ranks.get)[:k]


def draw(sample, paths, scores, phrase, heat_path, destination):
    image = np.asarray(sample.load_image())
    gt = sample.load_gt()
    fig = Figure(figsize=(16, 3.6), layout="constrained")
    axes = fig.subplots(1, 6)
    for ax in axes:
        ax.set_axis_off()
    axes[0].imshow(image)
    axes[0].set_title("RGB")
    axes[1].set_title("GT (ignore = magenta)")
    overlay = image.copy()
    for region, color in [(gt == 1, (0, 255, 100)), (gt == IGNORE, (255, 0, 255))]:
        overlay[region] = 0.45 * image[region] + 0.55 * np.array(color)
    axes[1].imshow(overlay)
    for method, ax in zip(METHODS, axes[2:5]):
        ax.set_title(f"{method}   IoU {scores[method]:.3f}" if method in scores else f"{method}   —")
        if method in paths:
            mask = load_mask(paths[method])
            overlay = image.copy()
            overlay[mask] = 0.45 * image[mask] + 0.55 * np.array((0, 255, 100))
            ax.imshow(overlay)
    axes[5].set_title("C heatmap [0, 1]")
    if available(heat_path):
        axes[5].imshow(load_heatmap(heat_path), cmap="inferno", vmin=0, vmax=1)
    title = (textwrap.fill(f"{sample.image_id}   Query: {sample.query}", 115)
             + "\n" + textwrap.fill(f"Noun phrase: {phrase}", 115))
    fig.set_figheight(3.2 + 0.27 * len(title.splitlines()))
    fig.suptitle(title)
    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        fig.savefig(temporary, dpi=120)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def visualize(cfg, pick, k, query_type=None):
    p = cfg["paths"]
    results = Path(p["results_dir"])
    check_rewrites_consistency(load_run_meta(cfg, METHODS))
    reported = {(r["image_id"], r["method"]): float(r["iou"])
                for r in read_rows(results / "per_image.csv") if r.get("missing", "").lower() != "true"}
    rewrite_path = Path(p["rewrites"])
    items = load_rewrites(rewrite_path)["items"] if available(rewrite_path) else {}
    allowed = None
    if query_type:
        allowed = {r["image_id"] for r in read_rows(Path(p["labels"])) if r["query_type"] == query_type}

    samples, paths, scores = {}, {}, {}
    try:
        dataset = dataset_from_config(cfg)
    except FileNotFoundError as exc:
        print(f"[경고] {exc}")
        return
    for s in dataset:
        key = s.image_id
        if allowed is not None and key not in allowed:
            continue
        samples[key], paths[key], scores[key] = s, {}, {}
        gt = None
        for m in METHODS:
            path = mask_dir(cfg, m) / f"{key}.png"
            if not available(path):
                continue
            with Image.open(path) as im:
                if im.size[::-1] != s.size_hw:
                    print(f"[경고] 크기가 다른 mask를 건너뜁니다 {path}")
                    continue
            paths[key][m] = path
            score = reported.get((key, m))
            if score is None:
                if gt is None:
                    gt = s.load_gt()
                score = float(per_image_iou(*intersect_union(load_mask(path), gt)))
            scores[key][m] = score

    selected = select(scores, pick, k, cfg["eval"]["seed"])
    out = results / "figures" / "qualitative"
    out.mkdir(parents=True, exist_ok=True)
    for key in selected:
        destination = out / f"{key}.png"
        if destination.exists():
            print(f"[안내] 기존 그림을 유지합니다 {destination}")
            continue
        phrase = items.get(key, {}).get("noun_phrase")
        if not phrase:
            print(f"[경고] {key}의 noun phrase가 없습니다")
        draw(samples[key], paths[key], scores[key], phrase or "—",
             Path(p["heatmaps_root"]) / "C" / f"{key}.png", destination)
        print(f"저장 {destination}")
    if not selected:
        print("[경고] 조건에 맞는 사례가 없습니다")


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--pick", choices=PICKS, default="worst")
    ap.add_argument("--k", type=int, default=6, help="선택할 최대 이미지 수")
    ap.add_argument("--type", help="labels.csv의 query_type 값")
    args = ap.parse_args()
    if args.k < 1:
        ap.error("--k는 1 이상이어야 합니다")
    visualize(config_from_args(args), args.pick, args.k, args.type)


if __name__ == "__main__":
    main()
