"""(C) rewrites.json의 noun phrase → SD 1.5 cross-attention heatmap → threshold → masks/C

python -m diffusion.run --split val                                   # backend=daam (config 기본)
python -m diffusion.run --split val --set diffusion.backend=hook      # DAAM이 안 될 때
"""
from __future__ import annotations

import json
from pathlib import Path

from common.config import base_arg_parser, config_from_args, mask_dir
from common.mask_io import save_heatmap
from common.runmeta import load_rewrites, package_versions, prepare_run_meta, rewrites_digest
from common.runner import run_per_image
from data.reasonseg import dataset_from_config
from diffusion.backends import build_heatmapper, word_report
from diffusion.heatmap import binarize

# 결과에 영향을 주는 설정 (바뀌면 resume 거부). save_heatmap 은 결과와 무관하므로 제외.
SETTING_KEYS_COMMON = ["model_id", "prompt_template", "image_size", "seed", "aggregate_words", "threshold"]
SETTING_KEYS = {"hook": ["timesteps", "resolutions", "dtype"],
                "daam": ["daam_strength", "daam_steps", "daam_guidance", "dtype"], "mock": []}


def predict_with_word_log(heatmapper, image, phrase: str, image_id: str, heat_dir: Path):
    """성공·실패한 추론만 기록한다. resume으로 건너뛴 기존 이미지는 재추론하지 않는다."""
    heatmapper.word_report = word_report(phrase)
    error = None
    try:
        return heatmapper(image, phrase)
    except BaseException as e:  # Ctrl+C로 멈춘 이미지도 성공처럼 기록되지 않게 한다
        error = repr(e)[:500]
        raise
    finally:
        report = heatmapper.word_report
        if error is not None:
            recorded = set(report["successful"]) | {v["word"] for v in report["failed"]}
            report["failed"].extend({"word": w, "error": error} for w in report["requested"]
                                    if w not in recorded)
        heat_dir.mkdir(parents=True, exist_ok=True)
        with (heat_dir / "_words.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(image_id=image_id, **report, error=error), ensure_ascii=False) + "\n")


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--method-name", default="C", help="출력 폴더 이름 (ablation 시 C_hook 등)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true", help="_run.json 설정 불일치 검사 무시")
    args = ap.parse_args()
    cfg = config_from_args(args)
    dcfg = cfg["diffusion"]
    backend = dcfg["backend"]
    samples = list(dataset_from_config(cfg))

    rw = load_rewrites(cfg["paths"]["rewrites"])
    missing = [s.image_id for s in samples if s.image_id not in rw["items"]]
    if missing:
        raise SystemExit(f"rewrites.json에 없는 이미지 {len(missing)}개 (예: {missing[:3]}). "
                         "팀원1의 최종 rewrites.json을 받았는지 확인하세요.")
    phrase = {k: v["noun_phrase"] for k, v in rw["items"].items()}

    out_dir = mask_dir(cfg, args.method_name)
    heat_dir = Path(cfg["paths"]["heatmaps_root"]) / args.method_name
    meta = {"method": "C", "backend": backend,
            "model_id": dcfg["model_id"] if backend != "mock" else "mock",
            "query_index": cfg["data"]["query_index"],
            "rewrites_digest": rewrites_digest(rw), "rewrites_path": cfg["paths"]["rewrites"],
            "prompt_version": rw["meta"].get("prompt_version"),
            "settings": {k: dcfg.get(k) for k in SETTING_KEYS_COMMON + SETTING_KEYS.get(backend, [])},
            "heatmap_dir": str(heat_dir) if dcfg.get("save_heatmap") else None,
            "versions": package_versions(["torch", "diffusers", "transformers", "daam"])}
    prepare_run_meta(out_dir, meta, force=args.force)
    print(f"rewrites digest={meta['rewrites_digest'][:16]}  backend={backend}")

    heatmapper = build_heatmapper(dcfg)

    def predict(s):
        heat = predict_with_word_log(heatmapper, s.load_image(), phrase[s.image_id], s.image_id, heat_dir)
        if dcfg.get("save_heatmap", True):
            save_heatmap(heat_dir / f"{s.image_id}.png", heat)
        return binarize(heat, dcfg.get("threshold", "otsu"))

    run_per_image(samples, out_dir, predict, overwrite=args.overwrite, desc=f"diffusion-{backend}")


if __name__ == "__main__":
    main()
