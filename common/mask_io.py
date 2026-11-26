"""Mask 파일 규칙 (팀 공통 인터페이스).

- 경로: {split_dir}/masks/<방법>/<이미지ID>.png
- 형식: 8-bit grayscale PNG, 원본 이미지와 같은 H x W
- 값: 255 = 물체(foreground), 0 = 배경
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image


def to_binary(mask: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """bool / 0-1 float / 0-255 uint8 mask를 bool로 변환."""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[0]
    if m.dtype == bool:
        return m
    if threshold is None:
        threshold = 127 if m.max(initial=0) > 1 else 0.5
    return m > threshold


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    """bool mask를 0/255 PNG로 atomic 저장 (세션이 끊겨도 깨진 파일이 남지 않게)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = to_binary(mask).astype(np.uint8) * 255
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(arr).save(tmp)
    os.replace(tmp, path)


def load_mask(path: str | Path) -> np.ndarray:
    """PNG mask를 bool array로 읽는다 (>127 이면 물체)."""
    arr = np.array(Image.open(path).convert("L"))
    return arr > 127


def save_heatmap(path: str | Path, heat: np.ndarray) -> None:
    """[0,1] float heatmap을 uint8 PNG로 저장 (threshold 재조정용)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(heat, dtype=np.float32), 0, 1)
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray((arr * 255).round().astype(np.uint8)).save(tmp)
    os.replace(tmp, path)


def load_heatmap(path: str | Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
