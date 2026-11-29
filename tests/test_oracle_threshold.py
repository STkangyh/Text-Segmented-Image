import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.config import load_config, mask_dir
from common.mask_io import load_heatmap, save_heatmap
from common.runmeta import atomic_write_json, read_json
from data.reasonseg import dataset_from_config
from diffusion import oracle_threshold as oracle
from diffusion.rethreshold import source_provenance


@pytest.fixture
def experiment(tmp_path, toy_root):
    data_root = tmp_path / "dataset"
    shutil.copytree(toy_root, data_root)
    cfg = load_config(overrides=[f"paths.data_root={data_root}", f"paths.output_root={tmp_path}"])
    atomic_write_json(mask_dir(cfg, "C") / "_run.json", dict(
        backend="daam", model_id="toy", prompt_version="v1", query_index=0,
        rewrites_digest="toy-digest", settings=dict(threshold=0.35, timesteps=[100])))
    for sample in dataset_from_config(cfg):
        gt = sample.load_gt()
        save_heatmap(Path(cfg["paths"]["heatmaps_root"]) / "C" / f"{sample.image_id}.png",
                     np.where(gt == 1, 0.8, 0.2))
    return cfg


def test_perfect_heatmaps_and_cli(experiment, monkeypatch, capsys):
    cfg = experiment
    masks = Path(cfg["paths"]["masks_root"])
    before = {p: p.read_bytes() for p in masks.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", ["oracle_threshold", "--split", "val", "--set",
                        f"paths.data_root={cfg['paths']['data_root']}", "--output-root",
                        cfg["paths"]["output_root"]])
    oracle.main()
    out = Path(cfg["paths"]["results_dir"])
    summary = read_json(out / "c_oracle_summary.json")
    assert summary["oracle"] is True
    assert summary["note"] == oracle.NOTE
    assert summary["oracle_metrics"] == dict(giou=100, ciou=100)
    assert summary["pointing"]["accuracy"] == 1
    assert summary["heatmap_provenance"]["rewrites_digest"] == "toy-digest"
    table = pd.read_csv(out / "c_oracle_per_image.csv")
    assert (table.best_iou >= table.global_iou).all()
    assert summary["oracle_metrics"]["giou"] >= summary["global_metrics"]["giou"]
    assert {p: p.read_bytes() for p in masks.rglob("*") if p.is_file()} == before
    assert not list(masks.rglob("*.png"))
    assert "장 누락" not in capsys.readouterr().out


def test_different_optima_and_aggregate_counts(experiment):
    cfg = experiment
    for idx, sample in enumerate(dataset_from_config(cfg)):
        gt = sample.load_gt()
        heat = np.where(gt == 1, 0.3 if idx % 2 else 0.9, 0.1 if idx % 2 else 0.6)
        save_heatmap(Path(cfg["paths"]["heatmaps_root"]) / "C" / f"{sample.image_id}.png", heat)
    summary = oracle.oracle_threshold(cfg)
    assert summary["oracle_metrics"] == dict(giou=100, ciou=100)
    assert summary["global_metrics"]["giou"] < 100
    table = pd.read_csv(Path(cfg["paths"]["results_dir"]) / "c_oracle_per_image.csv")
    assert (table.best_iou >= table.global_iou).all()


def test_tie_order_and_otsu():
    gt = np.array([[0, 1]], dtype=np.uint8)
    heat = np.array([[0.1, 0.9]])
    assert oracle.best_threshold(heat, gt, ["otsu", 0.7, 0.3])[0] == 0.3
    assert oracle.best_threshold(heat, gt, [0.95, "otsu"])[0] == "otsu"


def test_oracle_ciou_sums_best_iou_counts(experiment):
    cfg = experiment
    pairs = []
    for idx, sample in enumerate(dataset_from_config(cfg)):
        gt = sample.load_gt()
        heat = np.where(gt == 1, 0.8, 0.2)
        if idx % 2:
            heat[:, :heat.shape[1] // 2] = 0.9
        path = Path(cfg["paths"]["heatmaps_root"]) / "C" / f"{sample.image_id}.png"
        save_heatmap(path, heat)
        best = oracle.best_threshold(load_heatmap(path), gt)
        pairs.append(best[2:])
    inter, union = np.asarray(pairs).T
    summary = oracle.oracle_threshold(cfg)
    assert summary["oracle_metrics"]["ciou"] == pytest.approx(100 * inter.sum() / union.sum())
    assert summary["oracle_metrics"]["giou"] == pytest.approx(100 * (inter / union).mean())


def test_pointing_empty_ignore_and_first_maximum(experiment):
    cfg = experiment
    samples = list(dataset_from_config(cfg))
    # 첫 이미지의 GT를 비우고 나머지는 ignore 또는 동점 최댓값을 만든다.
    annotation = read_json(samples[0].json_path)
    atomic_write_json(samples[0].json_path, {**annotation, "shapes": []})
    ignored = 0
    for sample in samples[1:]:
        gt = sample.load_gt()
        heat = np.zeros_like(gt, dtype=float)
        if np.any(gt == 255):
            heat[gt == 255] = 1
            ignored += 1
        else:
            # 동점이면 np.argmax가 첫 배경 픽셀을 선택한다.
            heat[:] = 1
        save_heatmap(Path(cfg["paths"]["heatmaps_root"]) / "C" / f"{sample.image_id}.png", heat)
    summary = oracle.oracle_threshold(cfg)
    assert summary["pointing"] == dict(accuracy=0, hits=0, denominator=5, ignored=ignored, gt_empty=1)


def test_missing_policies(experiment, capsys):
    cfg = experiment
    next((Path(cfg["paths"]["heatmaps_root"]) / "C").glob("*.png")).unlink()
    summary = oracle.oracle_threshold(cfg)
    assert summary["missing_heatmaps"] == 1
    assert summary["pointing"]["denominator"] == 6
    assert summary["best_threshold_distribution"]["numeric_n"] == 5
    assert capsys.readouterr().out.count("heatmap 1장 누락") == 1
    cfg["eval"]["missing_pred"] = "error"
    with pytest.raises(FileNotFoundError, match="1장 누락"):
        oracle.oracle_threshold(cfg)


def test_selection_override_and_test_warning(experiment, capsys):
    cfg = experiment
    _, provenance = source_provenance(cfg, "C")
    path = Path(cfg["paths"]["results_dir"]) / "c_threshold.json"
    atomic_write_json(path, dict(threshold="otsu", split="val", **provenance))
    summary = oracle.oracle_threshold(cfg, 0.99)
    assert summary["global_threshold"] == "otsu"
    cfg["data"]["split"] = "test"
    oracle.oracle_threshold(cfg)
    assert "[주의] test의 oracle은 분석용입니다. threshold 선택에 쓰면 leakage" in capsys.readouterr().out


def test_test_reads_val_selection(experiment, capsys):
    val = experiment
    _, provenance = source_provenance(val, "C")
    atomic_write_json(Path(val["paths"]["results_dir"]) / "c_threshold.json",
                      dict(threshold=0.7, split="val", **provenance))
    cfg = load_config(overrides=[f"paths.data_root={val['paths']['data_root']}",
                                f"paths.output_root={val['paths']['output_root']}", "data.split=test"])
    shutil.copytree(Path(val["paths"]["heatmaps_root"]), Path(cfg["paths"]["heatmaps_root"]))
    shutil.copytree(mask_dir(val, "C"), mask_dir(cfg, "C"))
    assert oracle.oracle_threshold(cfg)["global_threshold"] == 0.7
    assert "[주의]" in capsys.readouterr().out


def test_all_empty_gt(experiment):
    cfg = experiment
    for sample in dataset_from_config(cfg):
        annotation = read_json(sample.json_path)
        atomic_write_json(sample.json_path, {**annotation, "shapes": []})
    summary = oracle.oracle_threshold(cfg)
    assert summary["pointing"]["accuracy"] is None
    assert summary["pointing"]["denominator"] == 0
