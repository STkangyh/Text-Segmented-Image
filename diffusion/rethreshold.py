"""저장된 heatmap(heatmaps/C/)으로 GPU 없이 threshold만 바꿔 mask를 다시 만든다.

python -m diffusion.rethreshold --split val --threshold 0.4 --method-name C_t040
python -m diffusion.rethreshold --split val --sweep 0.2 0.3 0.4 0.5 0.6 otsu   # C_t020 ... C_otsu 생성

threshold 선택은 val에서만 하고, 고른 값을 test에 그대로 적용할 것 (test에서 고르면 leakage).
"""
from __future__ import annotations

from pathlib import Path

from common.config import base_arg_parser, config_from_args, mask_dir
from common.mask_io import load_heatmap
from common.runmeta import prepare_run_meta, read_json
from common.runner import run_per_image
from data.reasonseg import dataset_from_config
from diffusion.heatmap import binarize


def _name(t) -> str:
    return "C_otsu" if str(t).lower() == "otsu" else f"C_t{int(round(float(t) * 100)):03d}"


def parse_threshold(value):
    if value == "otsu":
        return value
    t = float(value)
    if not 0 <= t <= 1:
        raise ValueError("threshold는 0~1 또는 otsu여야 합니다")
    return t


def source_provenance(cfg, source):
    path = mask_dir(cfg, source) / "_run.json"
    meta = read_json(path)
    for key in ("backend", "rewrites_digest"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ValueError(f"{path}에 {key} 값이 없습니다")
    keys = ("backend", "model_id", "prompt_version", "query_index")
    for key in keys:
        if key not in meta:
            raise ValueError(f"{path}에 {key} 값이 없습니다")
    if not isinstance(meta.get("settings"), dict):
        raise ValueError(f"{path}의 settings는 객체여야 합니다")
    provenance = {key: meta[key] for key in keys}
    provenance["settings"] = {k: v for k, v in meta["settings"].items() if k != "threshold"}
    return meta, provenance


def apply_from_val(cfg: dict, overwrite: bool = False, *, force: bool = False) -> None:
    path = Path(cfg["paths"]["output_root"]) / "val/results/c_threshold.json"
    selection = read_json(path)
    if selection.get("split") != "val":
        raise ValueError(f"{path}의 split은 val이어야 합니다")
    meta, provenance = source_provenance(cfg, "C")
    for key, value in provenance.items():
        if key not in selection or selection[key] != value:
            raise ValueError(f"현재 split의 {key} 값이 {path}와 다릅니다")
    threshold = parse_threshold(selection["threshold"])
    meta = dict(meta, method="C_val", c_threshold=selection, c_threshold_path=str(path))
    rethreshold(cfg, "C", threshold, "C_val", overwrite, force=force, meta=meta)


def rethreshold(cfg: dict, source: str, threshold, method_name: str, overwrite: bool = False,
                *, force: bool = False, meta: dict | None = None) -> None:
    heat_dir = Path(cfg["paths"]["heatmaps_root"]) / source
    if not heat_dir.is_dir():
        raise SystemExit(f"{heat_dir} 가 없습니다 (diffusion.save_heatmap=true 로 실행했는지 확인)")
    if meta is None:
        src_run = mask_dir(cfg, source) / "_run.json"
        meta = read_json(src_run) if src_run.exists() else {}
    meta = dict(meta, source=source, settings=dict(meta.get("settings", {}), threshold=threshold))
    out_dir = mask_dir(cfg, method_name)
    prepare_run_meta(out_dir, meta, force=force)
    samples = list(dataset_from_config(cfg))
    run_per_image(samples, out_dir, lambda s: binarize(load_heatmap(heat_dir / f"{s.image_id}.png"), threshold),
                  overwrite=overwrite, desc=f"rethreshold {method_name}")


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--source", default="C", help="heatmaps/<source>/ 를 읽는다")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--threshold", default=None)
    group.add_argument("--from-val", action="store_true", help="val에서 고른 threshold로 C_val 생성")
    ap.add_argument("--method-name", default=None)
    group.add_argument("--sweep", nargs="+", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true", help="출력 폴더의 _run.json 설정 불일치 검사 무시")
    args = ap.parse_args()
    cfg = config_from_args(args)
    if args.from_val:
        if args.source != "C" or args.method_name not in (None, "C_val"):
            ap.error("--from-val은 heatmaps/C에서 읽어 masks/C_val에 저장합니다")
        apply_from_val(cfg, args.overwrite, force=args.force)
    elif args.sweep:
        for t in args.sweep:
            rethreshold(cfg, args.source, t, _name(t), args.overwrite, force=args.force)
        print("평가: python -m eval.evaluate " + " ".join(f"--method {_name(t)}" for t in args.sweep))
    else:
        rethreshold(cfg, args.source, args.threshold, args.method_name or _name(args.threshold),
                    args.overwrite, force=args.force)


if __name__ == "__main__":
    main()
