"""toy 데이터와 mock mask로 정성 분석 CLI를 검증한다."""
import json

import numpy as np
import pytest
from PIL import Image

from common.config import load_config, mask_dir
from common.mask_io import save_heatmap, save_mask
from data.reasonseg import dataset_from_config
from eval.visualize import select
from tests.conftest import run_module


@pytest.mark.parametrize("pick,expected", [
    ("best", ["b", "c"]), ("worst", ["a", "c"]), ("all_fail", ["a"]),
    ("b_gt_c", ["b"]), ("c_gt_b", ["c"]),
])
def test_selection(pick, expected):
    scores = {"a": dict(A=0, B=0, C=0), "b": dict(B=1, C=0.4), "c": dict(B=0, C=1),
              "d": {}}
    assert select(scores, pick, 2, 7) == expected
    assert select(scores, "random", 8, 7) == select(dict(reversed(scores.items())), "random", 8, 7)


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
    proc = run_module("eval.visualize", "--set", f"paths.data_root={toy_root}", "--output-root",
                      str(tmp_path), "--type", "location", "--pick", "b_gt_c", "--k", "3")
    figures = list((out / "figures/qualitative").glob("*.png"))
    assert [p.stem for p in figures] == ["toy_000"]
    assert "[경고]" in proc.stdout and "masks/A" in proc.stdout
    with Image.open(figures[0]) as im:
        assert im.format == "PNG" and im.width > 3 * im.height
        rgb = np.asarray(im.convert("RGB"))
        assert np.any((rgb[..., 0] > 150) & (rgb[..., 1] < 70) & (rgb[..., 2] > 150))
