"""보조 비교용 층화 bootstrap (eval/bootstrap.py, eval/subset_diff.py)."""
import numpy as np
import pandas as pd
import pytest

from eval.bootstrap import stratified_bootstrap_delta_diff
from eval.subset_diff import compare, format_table, load_inputs, type_by_length


def _iu(ious):
    """IoU 목록 → (intersection, union). union 100으로 고정."""
    ious = np.asarray(ious, dtype=float)
    return (ious * 100).round(), np.full(len(ious), 100.0)


def test_point_estimate_and_ci_order():
    rng = np.random.default_rng(1)
    xa, xb = _iu(rng.uniform(0.0, 0.3, 40)), _iu(rng.uniform(0.5, 0.9, 40))   # Δx ≈ -0.55
    ya, yb = _iu(rng.uniform(0.3, 0.6, 30)), _iu(rng.uniform(0.4, 0.7, 30))   # Δy ≈ -0.1
    r = stratified_bootstrap_delta_diff(xa, xb, ya, yb, n_boot=500, seed=0)
    dx = (xa[0] / xa[1]).mean() - (xb[0] / xb[1]).mean()
    dy = (ya[0] / ya[1]).mean() - (yb[0] / yb[1]).mean()
    assert r["delta_x"] == pytest.approx(dx) and r["delta_y"] == pytest.approx(dy)
    assert r["diff"] == pytest.approx(dx - dy)
    assert r["ci975_lo"] <= r["ci950_lo"] <= r["diff"] <= r["ci950_hi"] <= r["ci975_hi"]
    assert r["ci975_hi"] < 0                       # 격차가 분명히 다르게 만든 데이터
    again = stratified_bootstrap_delta_diff(xa, xb, ya, yb, n_boot=500, seed=0)
    assert again == r                              # 같은 seed면 같은 결과


def test_same_gap_gives_ci_containing_zero():
    rng = np.random.default_rng(2)
    base = rng.uniform(0.2, 0.8, 50)
    xa, xb = _iu(base - 0.1), _iu(base)
    ya, yb = _iu(base[:30] - 0.1), _iu(base[:30])
    r = stratified_bootstrap_delta_diff(xa, xb, ya, yb, n_boot=300, seed=0)
    assert r["diff"] == pytest.approx(0, abs=1e-9)
    assert r["ci975_lo"] <= 0 <= r["ci975_hi"]


def test_paired_within_subset():
    # a = b + 상수 이면 subset 안의 Δ는 resample과 무관하게 일정하다 → diff의 CI 폭이 0
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0.2, 0.8, 20), rng.uniform(0.2, 0.8, 15)
    r = stratified_bootstrap_delta_diff(_iu(x - 0.2), _iu(x), _iu(y - 0.1), _iu(y), n_boot=200, seed=0)
    assert r["ci950_lo"] == pytest.approx(r["ci950_hi"], abs=1e-9) == pytest.approx(-0.1, abs=0.011)


def _per_image(tmp_path, n_func=12, n_part=4):
    rows, labs = [], []
    rng = np.random.default_rng(0)
    for k in range(n_func + n_part):
        iid = f"{k:03d}"
        typ = "function" if k < n_func else "part"
        sent = k % 2 == 0
        for m, iou in (("B", rng.uniform(0.5, 0.9)), ("C_val", rng.uniform(0.0, 0.4)), ("A", 0.5)):
            rows.append(dict(image_id=iid, method=m, intersection=round(iou * 100), union=100,
                             missing=False, is_sentence=sent))
        labs.append(dict(image_id=iid, query="q", query_type=typ))
    labs.append(dict(image_id="999", query="q", query_type="other"))   # 예측 없는 라벨은 무시
    pd.DataFrame(rows).to_csv(tmp_path / "per_image.csv", index=False)
    pd.DataFrame(labs).to_csv(tmp_path / "labels.csv", index=False)
    return load_inputs(tmp_path / "per_image.csv", tmp_path / "labels.csv")


def test_compare_small_subset_is_not_judged(tmp_path):
    per = _per_image(tmp_path, n_func=12, n_part=4)
    res = compare(per, n_boot=100, seed=0).set_index("comparison")
    assert res.loc["type", "n_x"] == 12 and res.loc["type", "n_y"] == 4
    assert not res.loc["type", "judged"] and not res.loc["type", "differs"]   # part 4장 < 10
    assert res.loc["length", "n_x"] == 8 and res.loc["length", "n_y"] == 8
    sub = per[per.method.isin(["B", "C_val"])]
    g = sub.assign(iou=sub.intersection / sub.union).pivot(index="image_id", columns="method", values="iou")
    f = g.loc[[f"{k:03d}" for k in range(12)]]
    p = g.loc[[f"{k:03d}" for k in range(12, 16)]]
    expect = 100 * ((f.C_val - f.B).mean() - (p.C_val - p.B).mean())
    assert res.loc["type", "diff"] == pytest.approx(expect)
    assert "판단 안 함" in format_table(res.reset_index())


def test_ids_with_leading_zeros_are_kept(tmp_path):
    per = _per_image(tmp_path)
    assert per["image_id"].iloc[0] == "000"
    tab = type_by_length(per, "C_val")
    assert tab.loc["합계", "합계"] == 16


def test_missing_method_raises(tmp_path):
    per = _per_image(tmp_path)
    with pytest.raises(ValueError):
        compare(per[per.method != "C_val"], n_boot=10)


def test_duplicate_rows_are_rejected(tmp_path):
    _per_image(tmp_path)
    per = pd.read_csv(tmp_path / "per_image.csv", dtype={"image_id": str})
    pd.concat([per, per.iloc[[0]]]).to_csv(tmp_path / "per_image.csv", index=False)
    with pytest.raises(ValueError, match="두 번 이상"):
        load_inputs(tmp_path / "per_image.csv", tmp_path / "labels.csv")


def test_unlabeled_image_is_an_error(tmp_path):
    _per_image(tmp_path)
    lab = pd.read_csv(tmp_path / "labels.csv", dtype={"image_id": str})
    lab[lab.image_id != "003"].to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(ValueError, match="labels.csv에 없는"):
        load_inputs(tmp_path / "per_image.csv", tmp_path / "labels.csv")


def test_method_id_sets_must_match(tmp_path):
    per = _per_image(tmp_path)
    drop = (per.method == "B") & (per.image_id == "000")
    with pytest.raises(ValueError, match="이미지 집합"):
        compare(per[~drop], n_boot=10)
