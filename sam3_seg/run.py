"""SAM 3 로 masks/A (원본 query) 또는 masks/B (rewrites.json의 noun phrase) 생성.

python -m sam3_seg.run --method A --split val
python -m sam3_seg.run --method B --split val
"""
from __future__ import annotations

from common.config import base_arg_parser, config_from_args, mask_dir
from common.runmeta import load_rewrites, package_versions, prepare_run_meta, rewrites_digest
from common.runner import run_per_image
from data.reasonseg import dataset_from_config
from sam3_seg.backends import build_sam3, select_mask


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--method", choices=["A", "B"], required=True)
    ap.add_argument("--method-name", default=None, help="출력 폴더 이름 (기본: --method 값). ablation용")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true", help="_run.json 설정 불일치 검사 무시")
    args = ap.parse_args()
    cfg = config_from_args(args)
    scfg = cfg["sam3"]
    samples = list(dataset_from_config(cfg))
    out_dir = mask_dir(cfg, args.method_name or args.method)

    meta = {"method": args.method, "backend": scfg["backend"],
            "model_id": scfg.get("model_id") if scfg["backend"] == "hf" else scfg["backend"],
            "query_index": cfg["data"]["query_index"],
            "settings": {k: scfg[k] for k in ("score_threshold", "combine", "empty_fallback", "mask_threshold")},
            "versions": package_versions(["torch", "transformers", "sam3"])}
    if scfg["backend"] == "official":
        meta["settings"]["dtype"] = scfg.get("dtype", "bfloat16")   # A와 B가 같은 autocast dtype인지 기록
    if args.method == "B":
        rw = load_rewrites(cfg["paths"]["rewrites"])
        missing = [s.image_id for s in samples if s.image_id not in rw["items"]]
        if missing:
            raise SystemExit(f"rewrites.json에 없는 이미지 {len(missing)}개 (예: {missing[:3]}). "
                             "rewrite를 먼저 끝까지 실행하세요.")
        phrase = {k: v["noun_phrase"] for k, v in rw["items"].items()}
        meta.update(rewrites_digest=rewrites_digest(rw), rewrites_path=cfg["paths"]["rewrites"],
                    prompt_version=rw["meta"].get("prompt_version"))
    prepare_run_meta(out_dir, meta, force=args.force)

    model = build_sam3(scfg)

    def predict(s):
        image = s.load_image()
        text = s.query if args.method == "A" else phrase[s.image_id]
        masks, scores = model.predict(image, text)
        return select_mask(masks, scores, (image.height, image.width), scfg["score_threshold"],
                           scfg["combine"], scfg["empty_fallback"])

    run_per_image(samples, out_dir, predict, overwrite=args.overwrite, desc=f"SAM3-{args.method}")


if __name__ == "__main__":
    main()
