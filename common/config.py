"""공통 config 로더.

모든 entry point는 같은 방식으로 config를 읽는다:
    python -m eval.evaluate --config configs/default.yaml --set data.split=test --set eval.n_bootstrap=2000
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def _set_by_dotted_key(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    """YAML을 읽고 `key.sub=value` 형태의 override를 적용한다. value는 YAML 문법으로 parse."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set 형식은 key.sub=value 입니다: {item!r}")
        key, raw = item.split("=", 1)
        _set_by_dotted_key(cfg, key.strip(), yaml.safe_load(raw))
    cfg["paths"] = resolve_paths(cfg)
    return cfg


def resolve_paths(cfg: dict) -> dict:
    """팀원 간 인터페이스가 되는 파일 경로를 한 곳에서 계산한다."""
    p = dict(cfg.get("paths", {}))
    split = cfg.get("data", {}).get("split", "val")

    def _abs(x: str) -> Path:
        x = Path(x).expanduser()
        return x if x.is_absolute() else (REPO_ROOT / x)

    data_root = _abs(p.get("data_root", "datasets/ReasonSeg"))
    output_root = _abs(p.get("output_root", "outputs"))
    split_dir = output_root / split
    p.update(
        data_root=str(data_root),
        output_root=str(output_root),
        split_dir=str(split_dir),
        rewrites=str(split_dir / "rewrites.json"),
        masks_root=str(split_dir / "masks"),
        heatmaps_root=str(split_dir / "heatmaps"),
        labels=str(split_dir / "labels.csv"),
        results_dir=str(split_dir / "results"),
    )
    return p


def mask_dir(cfg: dict, method: str) -> Path:
    return Path(cfg["paths"]["masks_root"]) / method


def base_arg_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config 경로")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="config 덮어쓰기 (여러 번 가능). 예: --set data.limit=5")
    ap.add_argument("--limit", type=int, default=None, help="data.limit 단축 옵션")
    ap.add_argument("--split", default=None, help="data.split 단축 옵션")
    ap.add_argument("--output-root", default=None, help="paths.output_root 단축 옵션")
    return ap


def config_from_args(args: argparse.Namespace) -> dict:
    overrides = list(args.set)
    if args.limit is not None:
        overrides.append(f"data.limit={args.limit}")
    if args.split is not None:
        overrides.append(f"data.split={args.split}")
    if args.output_root is not None:
        overrides.append(f"paths.output_root={args.output_root}")
    return load_config(args.config, overrides)
