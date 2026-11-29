"""ReasonSeg 정성 분석 그림을 이미지별로 저장한다.

best/worst는 선택한 방법의 평균 IoU, b_gt_c/c_gt_b는 양의 IoU 차이 순이다.
all_fail은 선택한 방법 모두 IoU가 0.5 미만인 사례를 평균 IoU 오름차순으로 고른다.
"""
from __future__ import annotations

import csv
import random
import textwrap
from collections import Counter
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
from eval.plot_font import apply_figure_font, korean_font_path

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


def select(scores, pick, k, seed, methods=METHODS, compare=("B", "C")):
    required = set(methods)
    if pick in ("b_gt_c", "c_gt_b"):
        required.update(compare)
    ids = sorted(image_id for image_id, values in scores.items() if required <= values.keys())
    if pick == "random":
        return random.Random(seed).sample(ids, min(k, len(ids)))
    ranks = {}
    for image_id in ids:
        values = scores[image_id]
        if pick in ("b_gt_c", "c_gt_b"):
            left, right = compare
            gap = values[left] - values[right]
            advantage = gap if pick == "b_gt_c" else -gap
            if advantage > 0:
                ranks[image_id] = -advantage
        else:
            selected = [values[m] for m in methods]
            if pick == "all_fail" and max(selected) >= 0.5:
                continue
            avg = mean(selected)
            ranks[image_id] = -avg if pick == "best" else avg
    return sorted(ranks, key=ranks.get)[:k]


def draw(sample, paths, scores, phrase, heat_path, destination, methods):
    missing_mask = "mask 없음" if korean_font_path() is not None else "no mask"
    image = np.asarray(sample.load_image())
    gt = sample.load_gt()
    columns = len(methods) + 3
    fig = Figure(figsize=(2.7 * columns, 3.6), layout="constrained")
    axes = fig.subplots(1, columns)
    for ax in axes:
        ax.set_axis_off()
    axes[0].imshow(image)
    axes[0].set_title("RGB")
    axes[1].set_title("GT (ignore = magenta)")
    overlay = image.copy()
    for region, color in [(gt == 1, (0, 255, 100)), (gt == IGNORE, (255, 0, 255))]:
        overlay[region] = 0.45 * image[region] + 0.55 * np.array(color)
    axes[1].imshow(overlay)
    foreground = gt == 1
    for method, ax in zip(methods, axes[2:-1]):
        ax.set_title(f"{method}   IoU {scores[method]:.3f}" if method in paths else f"{method} ({missing_mask})")
        overlay = image.copy()
        if method in paths:
            mask = load_mask(paths[method])
            overlay[mask] = 0.45 * image[mask] + 0.55 * np.array((255, 128, 0))
        ax.imshow(overlay)
        if foreground.any():
            height, width = foreground.shape
            ax.contour(np.arange(-1, width + 1), np.arange(-1, height + 1),
                       np.pad(foreground, 1), levels=[0.5], colors=["#00ff64"], linewidths=1)
            ax.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5))
    axes[-1].set_title("C heatmap [0, 1]")
    if heat_path is not None:
        axes[-1].imshow(load_heatmap(heat_path), cmap="inferno", vmin=0, vmax=1)
    title = (textwrap.fill(f"{sample.image_id}   Query: {sample.query}", 115)
             + "\n" + textwrap.fill(f"Noun phrase: {phrase}", 115))
    fig.set_figheight(3.2 + 0.27 * len(title.splitlines()))
    fig.suptitle(title)
    apply_figure_font(fig)
    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        fig.savefig(temporary, dpi=120)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def visualize(cfg, pick, k, query_type=None, methods=METHODS, compare=("B", "C")):
    p = cfg["paths"]
    results = Path(p["results_dir"])
    methods = tuple(dict.fromkeys(methods))
    scoring = methods
    if pick in ("b_gt_c", "c_gt_b"):
        scoring = tuple(dict.fromkeys((*methods, *compare)))
    check_rewrites_consistency(load_run_meta(cfg, list(dict.fromkeys((*METHODS, *scoring)))))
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
    missing = Counter()
    for s in dataset:
        key = s.image_id
        if allowed is not None and key not in allowed:
            continue
        samples[key], paths[key], scores[key] = s, {}, {}
        gt = None
        for m in scoring:
            path = mask_dir(cfg, m) / f"{key}.png"
            if not path.is_file():
                missing[f"masks/{m}"] += 1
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

    required = tuple(dict.fromkeys((*methods, *(compare if pick in ("b_gt_c", "c_gt_b") else ()))))
    candidates = sum(all(m in paths[key] for m in required) for key in samples)
    excluded = len(samples) - candidates
    print(f"[정보] 선택한 방법 중 mask가 없는 이미지 {excluded}장은 후보에서 제외 (후보 {candidates}장)")
    if not candidates:
        print(f"[경고] 선택한 방법({', '.join(required)})의 mask가 모두 있는 이미지가 없습니다. "
              "--output-root/--split/--method를 확인하세요")
        for name, count in missing.items():
            print(f"[경고] {name} 없음 {count}장")
        return
    selected = select(scores, pick, k, cfg["eval"]["seed"], methods, compare)
    out = results / "figures" / "qualitative" / (f"{pick}_{query_type}" if query_type else pick)
    out.mkdir(parents=True, exist_ok=True)
    for key in selected:
        destination = out / f"{key}.png"
        phrase = items.get(key, {}).get("noun_phrase")
        if not phrase:
            missing["noun phrase"] += 1
        heat_path = Path(p["heatmaps_root"]) / "C" / f"{key}.png"
        if not heat_path.is_file():
            missing["heatmaps/C"] += 1
            heat_path = None
        draw(samples[key], paths[key], scores[key], phrase or "—",
             heat_path, destination, methods)
        print(f"저장 {destination}")
    for name, count in missing.items():
        print(f"[경고] {name} 없음 {count}장")
    if not selected:
        print("[경고] 조건에 맞는 사례가 없습니다")


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--pick", choices=PICKS, default="worst")
    ap.add_argument("--k", type=int, default=6, help="선택할 최대 이미지 수")
    ap.add_argument("--type", help="labels.csv의 query_type 값")
    ap.add_argument("--method", action="append", help="그릴 방법 (여러 번 지정 가능, 기본 A B C)")
    ap.add_argument("--compare", nargs=2, default=("B", "C"), metavar=("LEFT", "RIGHT"),
                    help="b_gt_c는 왼쪽, c_gt_b는 오른쪽 IoU가 높은 사례를 선택 (기본 B C)")
    args = ap.parse_args()
    if args.type and Path(args.type).name != args.type:
        ap.error("--type에는 경로 대신 query_type 값을 지정하세요")
    if args.k < 1:
        ap.error("--k는 1 이상이어야 합니다")
    visualize(config_from_args(args), args.pick, args.k, args.type, args.method or METHODS, args.compare)


if __name__ == "__main__":
    main()
