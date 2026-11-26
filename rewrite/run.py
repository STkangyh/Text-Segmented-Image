"""query → noun phrase 를 한 번만 생성해 rewrites.json 에 캐시한다. (B)(C)는 이 파일만 읽는다.

python -m rewrite.run --split val                 # 이어서 실행: 이미 있는 이미지ID는 건너뜀
python -m rewrite.run --split val --overwrite     # 전부 다시 생성 (B, C 도 다시 만들어야 함!)
"""
from __future__ import annotations

import time
from pathlib import Path

from common.config import base_arg_parser, config_from_args
from common.runmeta import atomic_write_json, package_versions, read_json, rewrites_digest
from data.reasonseg import dataset_from_config
from rewrite.backends import build_rewriter
from rewrite.prompts import clean_noun_phrase

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(x, **_):
        return x


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    rcfg = cfg["rewrite"]
    out_path = Path(cfg["paths"]["rewrites"])
    ds = dataset_from_config(cfg)

    meta = {
        "backend": rcfg["backend"],
        "model_id": rcfg["model_id"] if rcfg["backend"] != "mock" else "mock",
        "prompt_version": rcfg["prompt_version"],
        "split": cfg["data"]["split"],
        "query_index": cfg["data"]["query_index"],
        "max_new_tokens": rcfg.get("max_new_tokens"),
        "quantization": rcfg.get("quantization") if rcfg["backend"] != "mock" else None,
        "versions": package_versions(["torch", "transformers"]),
    }
    data = {"meta": meta, "items": {}}
    if out_path.exists() and not args.overwrite:
        data = read_json(out_path)
        old = data.get("meta", {})
        for k in ("backend", "model_id", "prompt_version", "query_index", "quantization"):
            if old.get(k) != meta[k]:
                raise RuntimeError(
                    f"{out_path} 는 {k}={old.get(k)!r} 로 만들어졌는데 지금 설정은 {meta[k]!r} 입니다. "
                    "다른 output_root를 쓰거나 --overwrite 로 새로 만드세요.")

    todo = [s for s in ds if s.image_id not in data["items"]]
    print(f"rewrite: total={len(ds)} done={len(ds) - len(todo)} todo={len(todo)} → {out_path}")
    if todo:
        rewriter = build_rewriter(rcfg)
    for s in tqdm(todo, desc="rewrite"):
        raw = rewriter(s.load_image(), s.query, rcfg["prompt_version"])
        np_ = clean_noun_phrase(raw)
        if not np_:
            print(f"[warn] {s.image_id}: 빈 출력 → 원본 query 사용. raw={raw!r}")
            np_ = s.query
        data["items"][s.image_id] = {"query": s.query, "noun_phrase": np_, "raw_output": raw}
        data["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(out_path, data)   # 이미지 하나마다 저장 (세션 끊김 대비)

    print(f"완료: {len(data['items'])}개, digest={rewrites_digest(data)[:16]}")
    for iid, v in list(data["items"].items())[:5]:
        print(f"  [{iid}] {v['query'][:60]!r} → {v['noun_phrase']!r}")


if __name__ == "__main__":
    main()
