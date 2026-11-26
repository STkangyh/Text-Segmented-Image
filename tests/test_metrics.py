"""가짜 mask로 metric 정의를 손계산 값과 대조."""
import numpy as np
import pytest

from eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from eval.metrics import IGNORE, ciou, giou, intersect_union, per_image_iou


def _gt(h=10, w=10):
    gt = np.zeros((h, w), np.uint8)
    gt[:, :5] = 1          # 왼쪽 절반(50픽셀)이 물체
    return gt


def test_perfect_and_empty():
    gt = _gt()
    assert intersect_union(gt == 1, gt) == (50, 50)
    assert intersect_union(np.zeros_like(gt, bool), gt) == (0, 50)


def test_partial_overlap():
    gt = _gt()
    pred = np.zeros_like(gt, bool)
    pred[:, 3:8] = True    # 물체 2열(20) 겹침, 예측 50 → union = 50 + 50 - 20 = 80
    assert intersect_union(pred, gt) == (20, 80)


def test_ignore_pixels_excluded():
    gt = _gt()
    gt[:, 8:] = IGNORE     # 오른쪽 2열 ignore
    pred = np.ones_like(gt, bool)   # 전부 예측 → ignore 20픽셀은 FP로 세지 않음
    assert intersect_union(pred, gt) == (50, 80)


def test_union_zero_counts_as_one():
    assert per_image_iou(np.array([0]), np.array([0]))[0] == 1.0


def test_giou_vs_ciou_known_values():
    # 이미지1: 작은 물체 IoU=1 (I=10,U=10) / 이미지2: 큰 물체 IoU=0.5 (I=50,U=100)
    I, U = np.array([10, 50]), np.array([10, 100])
    assert giou(I, U) == pytest.approx(0.75)        # (1 + 0.5) / 2
    assert ciou(I, U) == pytest.approx(60 / 110)    # 큰 물체에 가중


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        intersect_union(np.zeros((5, 5), bool), np.zeros((6, 5), np.uint8))


def test_bootstrap_ci_contains_point_and_is_deterministic():
    rng = np.random.default_rng(1)
    U = rng.integers(50, 200, size=100)
    I = (U * rng.uniform(0, 1, size=100)).astype(int)
    b1 = bootstrap_ci(I, U, n_boot=500, seed=3)
    b2 = bootstrap_ci(I, U, n_boot=500, seed=3)
    assert b1 == b2
    assert b1["giou_lo"] <= giou(I, U) <= b1["giou_hi"]
    assert b1["ciou_lo"] <= ciou(I, U) <= b1["ciou_hi"]
    assert b1["giou_hi"] - b1["giou_lo"] > 0


def test_bootstrap_constant_has_zero_width():
    I, U = np.full(20, 5), np.full(20, 10)
    b = bootstrap_ci(I, U, n_boot=200)
    assert b["giou_lo"] == pytest.approx(0.5) and b["giou_hi"] == pytest.approx(0.5)


def test_paired_diff_identical_is_zero_and_better_is_positive():
    rng = np.random.default_rng(0)
    U = rng.integers(50, 200, size=80)
    I = (U * rng.uniform(0, 0.6, size=80)).astype(int)
    d0 = paired_bootstrap_diff(I, U, I, U, n_boot=300)
    assert d0["dgiou_lo"] == 0 and d0["dgiou_hi"] == 0
    I_better = np.minimum(U, I + 10)
    d1 = paired_bootstrap_diff(I_better, U, I, U, n_boot=300)
    assert d1["dgiou_lo"] > 0 and d1["p_giou_le0"] == 0.0
