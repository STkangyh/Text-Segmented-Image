"""GT로 이미지별 threshold 상한을 분석한다 (방법 성능이 아니며 GPU 불필요)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common.config import base_arg_parser, config_from_args
from common.mask_io import load_heatmap
from common.runmeta import atomic_write_json, read_json
from data.reasonseg import dataset_from_config
from diffusion.heatmap import binarize
from diffusion.rethreshold import parse_threshold, source_provenance
from diffusion.sweep_threshold import DEFAULT_GRID
from eval.metrics import IGNORE, ciou, giou, intersect_union, per_image_iou


NOTE = "GT로 이미지별 threshold를 고른 상한. 방법 성능으로 보고하지 말 것"


def best_threshold(heat, gt, grid=DEFAULT_GRID):
    """이미지 IoU, 작은 숫자 순으로 선택하며 Otsu는 동점이면 후순위다."""
    candidates = []
    for value in grid:
        threshold = parse_threshold(value)
        inter, union = intersect_union(binarize(heat, threshold), gt)
        iou = float(per_image_iou(inter, union))
        candidates.append((threshold, iou, inter, union))
    return max(candidates, key=lambda r: (r[1], -(float("inf") if r[0] == "otsu" else r[0])))


def oracle_threshold(cfg, threshold=0.35):
    split = cfg["data"]["split"]
    if split == "test":
        print("[주의] test의 oracle은 분석용입니다. threshold 선택에 쓰면 leakage")
    meta, provenance = source_provenance(cfg, "C")
    out = Path(cfg["paths"]["results_dir"])
    selection_path = out / "c_threshold.json"
    if not selection_path.is_file() and split != "val":
        selection_path = Path(cfg["paths"]["output_root"]) / "val/results/c_threshold.json"
    if selection_path.is_file():
        selection = read_json(selection_path)
        for key, value in provenance.items():
            if key not in selection or selection[key] != value:
                raise ValueError(f"현재 split의 {key} 값이 {selection_path}와 다릅니다")
        threshold = selection["threshold"]
    threshold = parse_threshold(threshold)
    samples = dataset_from_config(cfg)
    if not len(samples):
        raise ValueError("oracle을 분석할 이미지가 없습니다")
    heat_dir = Path(cfg["paths"]["heatmaps_root"]) / "C"
    rows, global_pairs, oracle_pairs = [], [], []
    missing = hits = ignored = empty = 0
    for sample in samples:
        gt = sample.load_gt()
        gt_empty = not bool(np.any(gt == 1))
        empty += int(gt_empty)
        path = heat_dir / f"{sample.image_id}.png"
        hit = None if gt_empty else False
        if not path.is_file():
            missing += 1
            if cfg["eval"].get("missing_pred") == "error":
                continue
            # 누락된 heatmap은 모든 후보에서 빈 mask로 채점한다. 최댓값은 정의하지 않는다.
            pair = intersect_union(np.zeros_like(gt, dtype=bool), gt)
            best = min(t for t in DEFAULT_GRID if t != "otsu")
            best_iou = float(per_image_iou(*pair))
            oracle_pair = pair
        else:
            heat = load_heatmap(path)
            pair = intersect_union(binarize(heat, threshold), gt)
            best, best_iou, inter, union = best_threshold(heat, gt)
            oracle_pair = (inter, union)
            peak_gt = gt.flat[int(np.argmax(heat))]
            if not gt_empty:
                hit = bool(peak_gt == 1)
                hits += int(hit)
                ignored += int(peak_gt == IGNORE)
        global_pairs.append(pair)
        oracle_pairs.append(oracle_pair)
        rows.append(dict(image_id=sample.image_id, best_threshold=best, best_iou=best_iou,
                         global_iou=float(per_image_iou(*pair)), hit=hit, gt_empty=gt_empty))
    if missing:
        if cfg["eval"].get("missing_pred") == "error":
            raise FileNotFoundError(f"{heat_dir}에서 heatmap {missing}장 누락")
        print(f"heatmap {missing}장 누락 (빈 mask로 평가, pointing은 실패로 집계)")

    def metrics(pairs):
        inter, union = np.asarray(pairs).T
        return dict(giou=100 * giou(inter, union), ciou=100 * ciou(inter, union))

    # 누락된 heatmap에는 실제 최적 threshold가 없으므로 분포에서 제외한다.
    observed = [r for r in rows if (heat_dir / f"{r['image_id']}.png").is_file()]
    numeric = [r["best_threshold"] for r in observed if r["best_threshold"] != "otsu"]
    quantiles = dict(zip(("min", "q25", "median", "q75", "max"),
                         np.quantile(numeric, [0, .25, .5, .75, 1]).tolist())) if numeric else None
    denominator = len(samples) - empty
    summary = dict(
        oracle=True, note=NOTE, split=split, n=len(samples), grid=DEFAULT_GRID,
        global_threshold=threshold,
        global_threshold_path=str(selection_path) if selection_path.is_file() else None,
        global_metrics=metrics(global_pairs), oracle_metrics=metrics(oracle_pairs),
        iou_unit="percent", per_image_iou_unit="fraction", missing_heatmaps=missing,
        pointing=dict(accuracy=hits / denominator if denominator else None, hits=hits,
                      denominator=denominator, ignored=ignored, gt_empty=empty),
        best_threshold_distribution=dict(numeric_n=len(numeric), quantiles=quantiles,
                                         otsu_n=sum(r["best_threshold"] == "otsu" for r in observed)),
        heatmap_provenance=dict(**provenance, rewrites_digest=meta["rewrites_digest"]),
    )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "c_oracle_per_image.csv", index=False)
    atomic_write_json(out / "c_oracle_summary.json", summary)
    print(NOTE)
    print(f"global threshold = {threshold}")
    print(pd.DataFrame([dict(분석="global", **summary["global_metrics"]),
                        dict(분석="oracle", **summary["oracle_metrics"])]).to_string(index=False))
    print(f"gIoU/cIoU 단위: %; pointing accuracy = {summary['pointing']['accuracy']} "
          f"({hits}/{denominator}), ignore {ignored}장, 빈 GT {empty}장 제외")
    print(f"best threshold 분위수 (숫자 후보): {quantiles}, "
          f"Otsu 선택 {summary['best_threshold_distribution']['otsu_n']}장")
    return summary


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--threshold", type=parse_threshold, default=0.35,
                    help="c_threshold.json이 없을 때 global 기준값 (기본 0.35)")
    args = ap.parse_args()
    oracle_threshold(config_from_args(args), args.threshold)


if __name__ == "__main__":
    main()
