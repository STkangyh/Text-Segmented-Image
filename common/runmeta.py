"""실행 메타데이터 (_run.json)와 rewrites.json 공통 처리.

(B)와 (C)가 *같은* rewrites.json을 읽었는지 eval 단계에서 검증하기 위해,
각 방법은 masks/<방법>/_run.json 에 rewrites digest를 기록한다.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any


def atomic_write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- rewrites.json
# 형식:
# {
#   "meta":  {"model_id": ..., "prompt_version": ..., "split": ..., "query_index": 0, ...},
#   "items": {"<image_id>": {"query": "...", "noun_phrase": "...", "raw_output": "..."}}
# }

def load_rewrites(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 가 없습니다. 팀원1이 먼저 `python -m rewrite.run` 으로 생성해야 합니다.")
    data = read_json(path)
    if "items" not in data:
        raise ValueError(f"{path}: 'items' 키가 없습니다. rewrites.json 형식을 확인하세요.")
    return data


def rewrites_digest(rewrites: dict) -> str:
    """noun phrase 내용만으로 계산한 sha256 (meta·순서와 무관)."""
    pairs = sorted((k, v["noun_phrase"]) for k, v in rewrites["items"].items())
    blob = json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------- _run.json

def package_versions(names: list[str]) -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for n in names:
        try:
            out[n] = getattr(importlib.import_module(n), "__version__", "unknown")
        except Exception:
            out[n] = None
    return out


def prepare_run_meta(out_dir: str | Path, meta: dict, force: bool = False) -> None:
    """이어서 실행(resume)할 때 설정이 바뀌었으면 섞이지 않도록 막는다.

    `rewrites_digest`·`backend` 같은 핵심 키가 기존 _run.json과 다르면 에러.
    --force 를 주면 기존 기록을 덮어쓴다 (이미 있는 mask는 --overwrite 없이는 그대로 skip 되니 주의).
    """
    out_dir = Path(out_dir)
    run_path = out_dir / "_run.json"
    critical = ["method", "backend", "rewrites_digest", "model_id", "prompt_version", "query_index", "settings"]
    if run_path.exists() and not force:
        old = read_json(run_path)
        diff = {k: (old.get(k), meta.get(k)) for k in critical
                if k in meta and old.get(k) != meta.get(k)}
        if diff:
            raise RuntimeError(
                f"{run_path} 의 기존 설정과 현재 설정이 다릅니다: {diff}\n"
                "이미 만든 mask와 섞이면 비교가 무의미해집니다. 새 폴더를 쓰거나, "
                "모두 다시 만들 거라면 --overwrite --force 로 실행하세요.")
    meta = dict(meta)
    meta.setdefault("started_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    atomic_write_json(run_path, meta)
