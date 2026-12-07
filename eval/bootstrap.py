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


def stratified_bootstrap_delta_diff(x_a, x_b, y_a, y_b, n_boot: int = 1000,
                                    cis: tuple[float, ...] = (0.95, 0.975), seed: int = 0) -> dict:
    """두 subset X, Y 사이에서 gIoU 격차가 다른지 본다: (Δ_X − Δ_Y), Δ = gIoU(a) − gIoU(b).

    x_a, x_b 는 subset X 의 (intersection, union) 쌍이고 같은 이미지 순서여야 한다. y 도 같다.
    X 와 Y 는 서로 다른 이미지이므로 subset마다 따로 복원추출한다(층화 bootstrap).
    한 subset 안에서는 a 와 b 를 같은 index로 계산한다(paired).
    난수: default_rng(seed) 하나에서 X 의 index를 먼저, Y 의 index를 나중에 뽑는다.
    반환 값은 0~1 단위다. cis 의 각 수준마다 lo/hi 를 `ci{수준*1000:g}_lo` 형태 키로 돌려준다.
    """
    (xia, xua), (xib, xub) = x_a, x_b
    (yia, yua), (yib, yub) = y_a, y_b
    nx, ny = len(xia), len(yia)
    assert nx == len(xib) and ny == len(yib), "subset 안에서 a, b 는 같은 이미지 집합이어야 합니다"
    if nx == 0 or ny == 0:
        raise ValueError("빈 subset 으로는 차이를 계산할 수 없습니다")
    full = lambda n: np.arange(n)[None, :]
    def delta(ia, ua, ib, ub, idx):
        return _stats(ia, ua, idx)[0] - _stats(ib, ub, idx)[0]

    dx0 = float(delta(xia, xua, xib, xub, full(nx))[0])
    dy0 = float(delta(yia, yua, yib, yub, full(ny))[0])
    rng = np.random.default_rng(seed)
    idx_x = rng.integers(0, nx, size=(n_boot, nx))
    idx_y = rng.integers(0, ny, size=(n_boot, ny))
    diff = delta(xia, xua, xib, xub, idx_x) - delta(yia, yua, yib, yub, idx_y)
    out = dict(delta_x=dx0, delta_y=dy0, diff=dx0 - dy0)
    for c in cis:
        lo, hi = _ci(diff, c)
        key = f"ci{c * 1000:g}"
        out[f"{key}_lo"], out[f"{key}_hi"] = lo, hi
    return out
