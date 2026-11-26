"""gIoU / cIoU (LISA 평가 정의와 동일).

- GT 값 255(ignore) 픽셀은 intersection·union 계산에서 제외
- 이미지별 IoU = I / U, union == 0 이면 1.0 (LISA: `acc_iou[union == 0] += 1.0`)
- gIoU = 이미지별 IoU 평균,  cIoU = ΣI / ΣU
"""
from __future__ import annotations

import numpy as np

IGNORE = 255


def intersect_union(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int]:
    """pred: bool (H,W), gt: uint8 (H,W) with 0/1/255 → (intersection, union) 픽셀 수"""
    if pred.shape != gt.shape:
        raise ValueError(f"pred {pred.shape} vs gt {gt.shape}")
    valid = gt != IGNORE
    p = pred.astype(bool) & valid
    g = (gt == 1) & valid
    return int(np.logical_and(p, g).sum()), int(np.logical_or(p, g).sum())


def per_image_iou(inter: np.ndarray, union: np.ndarray) -> np.ndarray:
    inter = np.asarray(inter, dtype=np.float64)
    union = np.asarray(union, dtype=np.float64)
    out = np.ones_like(inter)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def giou(inter: np.ndarray, union: np.ndarray) -> float:
    if len(inter) == 0:
        return float("nan")
    return float(per_image_iou(inter, union).mean())


def ciou(inter: np.ndarray, union: np.ndarray) -> float:
    u = float(np.sum(union))
    if len(inter) == 0:
        return float("nan")
    return float(np.sum(inter) / u) if u > 0 else 1.0
