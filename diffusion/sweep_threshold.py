"""방법 C의 저장된 heatmap에서 val threshold를 선택한다 (GPU 불필요)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import base_arg_parser, config_from_args
from common.mask_io import load_heatmap
from common.runmeta import atomic_write_json
from data.reasonseg import dataset_from_config
from diffusion.heatmap import binarize
from diffusion.rethreshold import parse_threshold, source_provenance
from eval.metrics import ciou, giou, intersect_union


DEFAULT_GRID = [i / 100 for i in range(5, 100, 5)] + ["otsu"]


def choose_threshold(rows, criterion):
    """criterion, cIoU, 작은 숫자 순. Otsu는 숫자 후보와 동점이면 후순위."""
    def rank(row):
        t = row["threshold"]
        return row[criterion], row["ciou"], -(float("inf") if t == "otsu" else t)

    return max(rows, key=rank)


def plot_sweep(rows, winner, criterion, path):
    from matplotlib.figure import Figure

    numeric = sorted((r for r in rows if r["threshold"] != "otsu"), key=lambda r: r["threshold"])
    otsu = next((r for r in rows if r["threshold"] == "otsu"), None)
    fig = Figure(figsize=(7, 4), constrained_layout=True)
    ax = fig.subplots()
    for metric, label, color in (("giou", "gIoU", "C0"), ("ciou", "cIoU", "C1")):
        if numeric:
            ax.plot([r["threshold"] for r in numeric], [r[metric] for r in numeric],
                    ".-", color=color, label=label)
        if otsu:
            ax.axhline(otsu[metric], linestyle=":", color=color, label=f"Otsu {label}")
    t = winner["threshold"]
    if t != "otsu":
        ax.axvline(t, color="0.4", linewidth=1)
        ax.scatter(t, winner[criterion], marker="*", s=120, color="black", zorder=4)
    ax.set(xlabel="threshold", ylabel="IoU (%)", xlim=(-0.02, 1.02),
           title=f"val · argmax {criterion} = {t}")
    ax.legend()
    fig.savefig(path, dpi=150)


def sweep_threshold(cfg, grid, criterion):
    if cfg["data"]["split"] != "val":
        raise SystemExit("threshold 선택은 val split에서만 가능합니다")
    meta, provenance = source_provenance(cfg, "C")
    samples = dataset_from_config(cfg)
    if not len(samples):
        raise ValueError("threshold를 평가할 val 이미지가 없습니다")
    heat_dir = Path(cfg["paths"]["heatmaps_root"]) / "C"
    counts = {parse_threshold(t): [] for t in grid}
    missing = 0
    strict = cfg["eval"].get("missing_pred") == "error"
    for sample in samples:
        path = heat_dir / f"{sample.image_id}.png"
        if not path.is_file():
            missing += 1
            if not strict:
                gt = sample.load_gt()
                empty_counts = intersect_union(np.zeros_like(gt, dtype=bool), gt)
                for pairs in counts.values():
                    pairs.append(empty_counts)
            continue
        gt = sample.load_gt()
        heat = load_heatmap(path)
        for t, pairs in counts.items():
            pairs.append(intersect_union(binarize(heat, t), gt))
    if missing:
        if strict:
            raise FileNotFoundError(f"{heat_dir}에서 heatmap {missing}장 누락")
        print(f"heatmap {missing}장 누락 (빈 mask로 평가)")
    rows = []
    for t, pairs in counts.items():
        inter, union = np.asarray(pairs).T
        rows.append(dict(threshold=t, giou=100 * giou(inter, union),
                         ciou=100 * ciou(inter, union), n=len(samples)))
    winner = choose_threshold(rows, criterion)
    out = Path(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "threshold_sweep.csv", index=False)
    plot_sweep(rows, winner, criterion, out / "threshold_sweep.png")
    atomic_write_json(out / "c_threshold.json", dict(
        threshold=winner["threshold"], criterion=criterion, split="val", n=len(samples),
        val_rewrites_digest=meta["rewrites_digest"], **provenance, created_at=datetime.now(timezone.utc).isoformat()))
    print(table.to_string(index=False))
    print(f"val에서 선택한 threshold = {winner['threshold']} ({criterion})")


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--grid", nargs="+", type=parse_threshold, default=DEFAULT_GRID)
    ap.add_argument("--criterion", choices=["giou", "ciou"], default="giou")
    args = ap.parse_args()
    sweep_threshold(config_from_args(args), args.grid, args.criterion)


if __name__ == "__main__":
    main()
