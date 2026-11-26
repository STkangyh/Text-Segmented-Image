"""이미지 단위 bootstrap CI.

이미지를 복원추출해 gIoU / cIoU 를 B번 다시 계산하고 percentile CI를 낸다.
방법 간 차이는 *같은* resample index로 두 방법을 동시에 계산(paired bootstrap)해서,
이미지 난이도 차이로 생기는 분산을 상쇄한다.
"""
from __future__ import annotations

import numpy as np

from eval.metrics import per_image_iou


def resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def _stats(inter: np.ndarray, union: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inter = np.asarray(inter, dtype=np.float64)
    union = np.asarray(union, dtype=np.float64)
    iou = per_image_iou(inter, union)
    g = iou[idx].mean(axis=1)
    us = union[idx].sum(axis=1)
    c = np.where(us > 0, inter[idx].sum(axis=1) / np.maximum(us, 1e-12), 1.0)
    return g, c


def _ci(samples: np.ndarray, ci: float) -> tuple[float, float]:
    a = (1 - ci) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def bootstrap_ci(inter, union, n_boot: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    n = len(inter)
    if n == 0:
        nan = float("nan")
        return dict(giou_lo=nan, giou_hi=nan, ciou_lo=nan, ciou_hi=nan)
    g, c = _stats(inter, union, resample_indices(n, n_boot, seed))
    glo, ghi = _ci(g, ci)
    clo, chi = _ci(c, ci)
    return dict(giou_lo=glo, giou_hi=ghi, ciou_lo=clo, ciou_hi=chi)


def paired_bootstrap_diff(inter_a, union_a, inter_b, union_b, n_boot: int = 1000,
                          ci: float = 0.95, seed: int = 0) -> dict:
    """(a - b) 의 gIoU·cIoU 차이와 CI. a, b 는 같은 이미지 순서여야 한다."""
    n = len(inter_a)
    assert n == len(inter_b), "paired bootstrap은 같은 이미지 집합이어야 합니다"
    idx = resample_indices(n, n_boot, seed)
    ga, ca = _stats(inter_a, union_a, idx)
    gb, cb = _stats(inter_b, union_b, idx)
    dg, dc = ga - gb, ca - cb
    glo, ghi = _ci(dg, ci)
    clo, chi = _ci(dc, ci)
    return dict(
        dgiou_lo=glo, dgiou_hi=ghi, dciou_lo=clo, dciou_hi=chi,
        # 차이가 0 이하로 나온 bootstrap 비율 (단측 p-value 근사, 참고용)
        p_giou_le0=float((dg <= 0).mean()), p_ciou_le0=float((dc <= 0).mean()),
    )
