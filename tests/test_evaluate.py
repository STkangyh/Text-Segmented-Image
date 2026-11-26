"""toy dataset + 가짜 예측 mask 폴더로 eval 전체 경로 검증."""
import numpy as np
import pandas as pd
import pytest

from common.config import load_config, mask_dir
from common.mask_io import save_mask
from common.runmeta import atomic_write_json
from data.reasonseg import dataset_from_config
from eval.evaluate import DigestMismatch, run_evaluation
from eval.label_queries import auto_label, build_labels


@pytest.fixture()
def cfg(toy_root, tmp_path):
    return load_config(None, [f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}",
                              "eval.n_bootstrap=200", "eval.methods=[P, E, H]",
                              "eval.pairs=[[P, E], [H, E]]"])


def _write_fake_masks(cfg, digest_p="d1", digest_h="d1"):
    samples = list(dataset_from_config(cfg))
    for s in samples:
        gt = s.load_gt()
        save_mask(mask_dir(cfg, "P") / f"{s.image_id}.png", gt == 1)                 # 정답
        save_mask(mask_dir(cfg, "E") / f"{s.image_id}.png", np.zeros_like(gt, bool))  # 빈 예측
        if s.image_id != "toy_005":                                                  # H는 1장 누락
            half = (gt == 1).copy()
            cols = np.where(half.any(0))[0]
            half[:, cols[len(cols) // 2]:] = False                                   # 물체 왼쪽 절반만
            save_mask(mask_dir(cfg, "H") / f"{s.image_id}.png", half)
    atomic_write_json(mask_dir(cfg, "P") / "_run.json", {"backend": "fake", "rewrites_digest": digest_p})
    atomic_write_json(mask_dir(cfg, "E") / "_run.json", {"backend": "fake"})
    atomic_write_json(mask_dir(cfg, "H") / "_run.json", {"backend": "fake", "rewrites_digest": digest_h})
    return samples


def test_end_to_end_fake_masks(cfg):
    samples = _write_fake_masks(cfg)
    lab = build_labels(samples)
    lab.to_csv(cfg["paths"]["labels"], index=False)
    per_image, results, diffs = run_evaluation(cfg, make_plots=True)

    allr = results[results.subset == "all"].set_index("method")
    assert allr.loc["P", "gIoU"] == pytest.approx(100) and allr.loc["P", "cIoU"] == pytest.approx(100)
    assert allr.loc["E", "gIoU"] == pytest.approx(0) and allr.loc["E", "cIoU"] == pytest.approx(0)
    assert allr.loc["H", "missing"] == 1
    h = per_image[(per_image.method == "H") & (per_image.image_id != "toy_005")]
    assert h["iou"].between(0.4, 0.6).all()                       # 절반 정도
    assert per_image.query("method=='H' and image_id=='toy_005'")["iou"].item() == 0  # 누락 = 빈 mask

    assert any(s.startswith("type:") for s in results.subset)    # 유형별 집계 생성
    assert {"length:short", "length:long"} <= set(results.subset)
    pe = diffs[(diffs.pair == "P-E") & (diffs.subset == "all")].iloc[0]
    assert pe.dgIoU == pytest.approx(100) and pe.dgIoU_lo == pytest.approx(100)
    assert not pe.gIoU_sig          # toy는 6장 < MIN_N_FOR_SIG 이므로 유의 표시를 하지 않는다

    out = cfg["paths"]["results_dir"]
    for f in ["results.csv", "diffs.csv", "per_image.csv", "figures/giou_by_type.png"]:
        assert (pd.io.common.Path(out) / f).exists()


def test_digest_mismatch_is_rejected(cfg):
    _write_fake_masks(cfg, digest_p="aaa", digest_h="bbb")
    with pytest.raises(DigestMismatch):
        run_evaluation(cfg, make_plots=False)
    run_evaluation(cfg, allow_digest_mismatch=True, make_plots=False)


def test_label_rules():
    assert auto_label("the person who is not wearing a hat") == "negation"
    assert auto_label("the part of the bike you hold while riding") == "part"
    assert auto_label("the cup on the left of the laptop") == "location"
    assert auto_label("something used to cut paper") == "function"
    assert auto_label("the zebra") == "other"


def test_labels_preserve_manual_edits(cfg):
    samples = list(dataset_from_config(cfg))
    first = build_labels(samples)
    first.loc[0, "query_type"] = "part"
    first.loc[0, "note"] = "checked"
    again = build_labels(samples, existing=first)
    assert again.loc[0, "query_type"] == "part" and again.loc[0, "note"] == "checked"
