"""toy 데이터와 mock mask로 정성 분석 CLI를 검증한다."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from common.config import load_config, mask_dir
from common.mask_io import save_heatmap, save_mask
from common.runmeta import atomic_write_json, read_json, rewrites_digest
from data.reasonseg import dataset_from_config
from eval.visualize import select
from tests.conftest import run_module


def _write_run_meta(cfg, methods=("B", "C")):
    """정성 선택 테스트용 mask에도 유효한 provenance를 붙인다."""
    rw = Path(cfg["paths"]["rewrites"])
    digest = rewrites_digest(read_json(rw)) if rw.exists() else "toy-digest"
    for method in methods:
        atomic_write_json(mask_dir(cfg, method) / "_run.json", {"rewrites_digest": digest})


@pytest.mark.parametrize("pick,expected", [
    ("best", ["b", "c"]), ("worst", ["a", "c"]), ("all_fail", ["a"]),
    ("b_gt_c", ["b"]), ("c_gt_b", ["c"]),
])
def test_selection(pick, expected):
    scores = {"a": dict(A=0, B=0, C=0), "b": dict(B=1, C=0.4), "c": dict(B=0, C=1),
              "d": {}}
    assert select(scores, pick, 2, 7, ("B", "C")) == expected
    assert select(scores, "random", 8, 7, ("B", "C")) == select(
        dict(reversed(scores.items())), "random", 8, 7, ("B", "C"))


@pytest.mark.parametrize("pick", ["random", "worst", "best"])
def test_partial_masks_limit_candidates(toy_root, tmp_path, pick):
    cfg = load_config(overrides=[f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}"])
    samples = list(dataset_from_config(cfg))
    for sample in samples[:2]:
        for method in ("B", "C"):
            save_mask(mask_dir(cfg, method) / f"{sample.image_id}.png", sample.load_gt() == 1)
    _write_run_meta(cfg)
    proc = run_module("eval.visualize", "--set", f"paths.data_root={toy_root}",
                      "--output-root", str(tmp_path), "--pick", pick, "--k", "6",
                      "--method", "B", "--method", "C")
    figures = tmp_path / "val/results/figures/qualitative" / pick
    assert {p.stem for p in figures.glob("*.png")} == {s.image_id for s in samples[:2]}
    assert f"이미지 {len(samples) - 2}장은 후보에서 제외 (후보 2장)" in proc.stdout
    assert "[경고] heatmaps/C 없음 2장" in proc.stdout
    assert "[경고] noun phrase 없음 2장" in proc.stdout


def test_no_complete_masks_creates_no_figure(toy_root, tmp_path):
    cfg = load_config(overrides=[f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}"])
    sample = next(iter(dataset_from_config(cfg)))
    save_mask(mask_dir(cfg, "B") / f"{sample.image_id}.png", sample.load_gt() == 1)
    _write_run_meta(cfg)
    proc = run_module("eval.visualize", "--set", f"paths.data_root={toy_root}",
                      "--output-root", str(tmp_path), "--pick", "random", "--k", "5",
                      "--method", "B", "--method", "C")
    assert "(후보 0장)" in proc.stdout
    assert "[경고] 선택한 방법(B, C)의 mask가 모두 있는 이미지가 없습니다." in proc.stdout
    assert "--output-root/--split/--method를 확인하세요" in proc.stdout
    assert not list((tmp_path / "val/results/figures").rglob("*.png"))


@pytest.mark.parametrize("with_csv", [False, True])
def test_visualize_cli(toy_root, tmp_path, with_csv):
    cfg = load_config(overrides=[f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}"])
    split = tmp_path / "val"
    out = split / "results"
    out.mkdir(parents=True)
    samples = list(dataset_from_config(cfg))[:2]
    rows = ["image_id,method,iou,missing"]
    for i, sample in enumerate(samples):
        gt = sample.load_gt()
        for method, correct in [("B", i == 0), ("C", i == 1)]:
            save_mask(mask_dir(cfg, method) / f"{sample.image_id}.png", (gt == 1) & correct)
            rows.append(f"{sample.image_id},{method},{int(correct)},False")
    (split / "labels.csv").write_text("image_id,query_type\ntoy_000,location\ntoy_001,other\n")
    (split / "rewrites.json").write_text(json.dumps({"items": {"toy_000": {"noun_phrase": "red box"}}}))
    if with_csv:
        (out / "per_image.csv").write_text("\n".join(rows))
        save_heatmap(split / "heatmaps/C/toy_000.png", samples[0].load_gt() == 1)
    _write_run_meta(cfg)
    proc = run_module("eval.visualize", "--set", f"paths.data_root={toy_root}", "--output-root",
                      str(tmp_path), "--type", "location", "--pick", "b_gt_c", "--k", "3",
                      "--method", "B", "--method", "C")
    figures = list((out / "figures/qualitative/b_gt_c_location").glob("*.png"))
    assert [p.stem for p in figures] == ["toy_000"]
    assert "이미지 0장은 후보에서 제외 (후보 1장)" in proc.stdout
    with Image.open(figures[0]) as im:
        assert im.format == "PNG" and im.width > 3 * im.height
        rgb = np.asarray(im.convert("RGB"))
        assert np.any((rgb[..., 0] > 150) & (rgb[..., 1] < 70) & (rgb[..., 2] > 150))


def test_custom_methods_and_overwrite(toy_root, tmp_path):
    cfg = load_config(overrides=[f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}"])
    samples = list(dataset_from_config(cfg))
    results = tmp_path / "val/results"
    results.mkdir(parents=True)
    methods = ("B", "C_t040")
    for sample in samples[:2]:
        for method in methods:
            save_mask(mask_dir(cfg, method) / f"{sample.image_id}.png", sample.load_gt() == 1)

    left, right = (s.image_id for s in samples[:2])
    csv_path = results / "per_image.csv"

    def write_scores(left_score):
        csv_path.write_text(f"image_id,method,iou\n{left},B,{left_score}\n{left},C_t040,0.1\n"
                            f"{right},B,0.1\n{right},C_t040,0.8\n")

    write_scores(0.9)
    args = ("--set", f"paths.data_root={toy_root}", "--output-root", str(tmp_path),
            "--method", "B", "--method", "C_t040", "--compare", *methods)
    _write_run_meta(cfg, methods)
    proc = run_module("eval.visualize", *args, "--pick", "b_gt_c")
    for method in methods:
        assert proc.stdout.count(f"masks/{method} 없음 {len(samples) - 2}장") == 1
    root = results / "figures/qualitative"
    figure = root / "b_gt_c" / f"{left}.png"
    assert list(figure.parent.glob("*.png")) == [figure]
    with Image.open(figure) as im:
        # 두 방법을 선택하면 RGB, GT, 방법 둘, heatmap까지 다섯 패널이다.
        assert 3.5 < im.width / im.height < 4
    original = figure.read_bytes()
    run_module("eval.visualize", *args, "--pick", "c_gt_b")
    assert [p.stem for p in (root / "c_gt_b").glob("*.png")] == [right]
    assert figure.read_bytes() == original

    write_scores(0.7)
    run_module("eval.visualize", *args, "--pick", "b_gt_c")
    assert figure.read_bytes() != original


def test_all_fail_requires_each_selected_method():
    scores = {"both": {"B": 0.2, "C_t040": 0.4, "A": 1},
              "missing": {"A": 0, "B": 0, "C": 0},
              "boundary": {"B": 0.5, "C_t040": 0}}
    assert select(scores, "all_fail", 3, 7, ("B", "C_t040")) == ["both"]


def test_compare_requires_masks_for_display_and_compare():
    scores = {"only_compare": {"B": 0.9, "C": 0.1},
              "only_display": {"A": 0.9, "B": 0.8},
              "complete": {"A": 0.7, "B": 0.8, "C": 0.1}}
    assert select(scores, "b_gt_c", 3, 7, ("A",), ("B", "C")) == ["complete"]
