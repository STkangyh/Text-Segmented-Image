"""저장된 heatmap(heatmaps/C/)으로 GPU 없이 threshold만 바꿔 mask를 다시 만든다.

python -m diffusion.rethreshold --split val --threshold 0.4 --method-name C_t040
python -m diffusion.rethreshold --split val --sweep 0.2 0.3 0.4 0.5 0.6 otsu   # C_t020 ... C_otsu 생성

threshold 선택은 val에서만 하고, 고른 값을 test에 그대로 적용할 것 (test에서 고르면 leakage).
"""
from __future__ import annotations

from pathlib import Path

from common.config import base_arg_parser, config_from_args, mask_dir
from common.mask_io import load_heatmap
from common.runmeta import atomic_write_json, read_json
from common.runner import run_per_image
from data.reasonseg import dataset_from_config
from diffusion.heatmap import binarize


def _name(t) -> str:
    return "C_otsu" if str(t).lower() == "otsu" else f"C_t{int(round(float(t) * 100)):03d}"


def rethreshold(cfg: dict, source: str, threshold, method_name: str, overwrite: bool = False) -> None:
    heat_dir = Path(cfg["paths"]["heatmaps_root"]) / source
    src_run = mask_dir(cfg, source) / "_run.json"
    if not heat_dir.is_dir():
        raise SystemExit(f"{heat_dir} 가 없습니다 (diffusion.save_heatmap=true 로 실행했는지 확인)")
    meta = read_json(src_run) if src_run.exists() else {}
    meta = dict(meta, source=source, settings=dict(meta.get("settings", {}), threshold=threshold))
    out_dir = mask_dir(cfg, method_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "_run.json", meta)
    samples = list(dataset_from_config(cfg))
    run_per_image(samples, out_dir, lambda s: binarize(load_heatmap(heat_dir / f"{s.image_id}.png"), threshold),
                  overwrite=overwrite, desc=f"rethreshold {method_name}")


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--source", default="C", help="heatmaps/<source>/ 를 읽는다")
    ap.add_argument("--threshold", default=None)
    ap.add_argument("--method-name", default=None)
    ap.add_argument("--sweep", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    if args.sweep:
        for t in args.sweep:
            rethreshold(cfg, args.source, t, _name(t), args.overwrite)
        print("평가: python -m eval.evaluate " + " ".join(f"--method {_name(t)}" for t in args.sweep))
    elif args.threshold is not None:
        rethreshold(cfg, args.source, args.threshold, args.method_name or _name(args.threshold), args.overwrite)
    else:
        ap.error("--threshold 또는 --sweep 중 하나가 필요합니다")


if __name__ == "__main__":
    main()
