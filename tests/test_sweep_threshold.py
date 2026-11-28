import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from common.config import load_config, mask_dir
from common.mask_io import load_heatmap, load_mask, save_heatmap, save_mask
from common.runmeta import atomic_write_json, read_json, rewrites_digest
from data.reasonseg import dataset_from_config
from diffusion import rethreshold, sweep_threshold as sweep
from diffusion.heatmap import binarize
from eval.evaluate import run_evaluation


@pytest.fixture
def experiment(tmp_path, toy_root):
    overrides = [f"paths.data_root={toy_root}", f"paths.output_root={tmp_path}",
                 "eval.n_bootstrap=5"]
    configs = []
    for split in ("val", "test"):
        cfg = load_config(overrides=overrides + [f"data.split={split}"])
        configs.append(cfg)
        samples = list(dataset_from_config(cfg))
        phrase = "red object" if split == "val" else "blue object"
        rewrites = {"items": {s.image_id: {"noun_phrase": phrase} for s in samples}}
        atomic_write_json(mask_dir(cfg, "C") / "_run.json", dict(
            backend="hook", model_id="toy", query_index=0, prompt_version="v1",
            settings=dict(timesteps=[100, 200], threshold=0.3 if split == "val" else 0.4),
            rewrites_digest=rewrites_digest(rewrites)))
        heat_dir = Path(cfg["paths"]["heatmaps_root"]) / "C"
        for sample in samples:
            gt = sample.load_gt()
            # ignore에도 높은 값을 넣어 eval과 같은 픽셀을 제외하는지 확인한다.
            save_heatmap(heat_dir / f"{sample.image_id}.png", np.where(gt != 0, 0.8, 0.2))
    return configs


def test_sweep_matches_eval(experiment, monkeypatch, capsys):
    cfg, _ = experiment
    heat_dir = Path(cfg["paths"]["heatmaps_root"]) / "C"
    (heat_dir / "toy_005.png").unlink()
    reads = []

    def counted_read(path):
        reads.append(path)
        return load_heatmap(path)

    monkeypatch.setattr(sweep, "load_heatmap", counted_read)
    grid = [0.1, 0.5, 0.9, "otsu"]
    sweep.sweep_threshold(cfg, grid, "giou")
    assert sorted(reads) == sorted(heat_dir.glob("*.png"))
    assert capsys.readouterr().out.count("heatmap 1장 누락") == 1
    assert not list(Path(cfg["paths"]["masks_root"]).rglob("*.png"))
    out = Path(cfg["paths"]["results_dir"])
    with Image.open(out / "threshold_sweep.png") as plot:
        plot.verify()
    table = pd.read_csv(out / "threshold_sweep.csv").set_index("threshold")
    for t in grid:
        for path in reads:
            save_mask(mask_dir(cfg, str(t)) / path.name, binarize(load_heatmap(path), t))
    _, results, _ = run_evaluation(cfg, list(map(str, grid)), make_plots=False)
    for row in results.query("subset == 'all'").itertuples():
        actual = table.loc[row.method]
        assert (actual.giou, actual.ciou, actual.n) == pytest.approx((row.gIoU, row.cIoU, row.n))
    cfg["eval"]["missing_pred"] = "error"
    with pytest.raises(FileNotFoundError, match="1장 누락"):
        sweep.sweep_threshold(cfg, grid, "giou")


def test_selection_order():
    def row(t, g, c):
        return dict(threshold=t, giou=g, ciou=c)

    rows = [row("otsu", 80, 70), row(0.3, 80, 60), row(0.7, 80, 70),
            row(0.5, 80, 70), row(0.9, 60, 90)]
    assert sweep.choose_threshold(rows, "giou")["threshold"] == 0.5
    assert sweep.choose_threshold(rows, "ciou")["threshold"] == 0.9


def test_sweep_refuses_test(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sweep_threshold", "--split", "test", "--output-root", str(tmp_path)])
    with pytest.raises(SystemExit, match="val"):
        sweep.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("grid", [["0.9", "0.5"], ["otsu"]])
def test_apply_val(experiment, toy_root, tmp_path, monkeypatch, grid, capsys):
    val, test = experiment
    args = ["--set", f"paths.data_root={toy_root}", "--output-root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["sweep_threshold", "--grid", *grid, "--split", "val", *args])
    sweep.main()
    path = Path(val["paths"]["results_dir"]) / "c_threshold.json"
    assert "장 누락" not in capsys.readouterr().out
    selection = read_json(path)
    val_digest = read_json(mask_dir(val, "C") / "_run.json")["rewrites_digest"]
    assert selection["val_rewrites_digest"] == val_digest
    assert "rewrites_digest" not in selection
    assert selection["settings"] == {"timesteps": [100, 200]}
    expected = "otsu" if grid == ["otsu"] else 0.5
    assert selection["threshold"] == expected
    assert (selection["split"], selection["criterion"], selection["n"]) == ("val", "giou", 6)
    monkeypatch.setattr(sys, "argv", ["rethreshold", "--split", "test", "--from-val", *args])
    rethreshold.main()
    dest = mask_dir(test, "C_val")
    meta = read_json(dest / "_run.json")
    assert meta["c_threshold"] == selection
    assert meta["c_threshold_path"] == str(path)
    assert meta["settings"]["threshold"] == expected
    for heat in (Path(test["paths"]["heatmaps_root"]) / "C").glob("*.png"):
        np.testing.assert_array_equal(load_mask(dest / heat.name), binarize(load_heatmap(heat), expected))

    source_path = mask_dir(test, "C") / "_run.json"
    source = read_json(source_path)
    assert meta["rewrites_digest"] == source["rewrites_digest"] != val_digest
    for key, value in dict(backend="daam", model_id="other", prompt_version="v2", query_index=1,
                           settings={**source["settings"], "timesteps": [300]}).items():
        atomic_write_json(source_path, {**source, key: value})
        with pytest.raises(ValueError, match=key):
            rethreshold.main()
        assert read_json(dest / "_run.json") == meta
    atomic_write_json(source_path, source)
    atomic_write_json(path, {**selection, "threshold": 0.6})
    with pytest.raises(RuntimeError, match="settings"):
        rethreshold.main()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--force", "--overwrite"])
    rethreshold.main()
    assert read_json(dest / "_run.json")["settings"]["threshold"] == 0.6


@pytest.mark.parametrize("option", ["--threshold", "--sweep"])
def test_from_val_excludes_manual_options(monkeypatch, option):
    monkeypatch.setattr(sys, "argv", ["rethreshold", "--from-val", option, "0.5"])
    with pytest.raises(SystemExit) as error:
        rethreshold.main()
    assert error.value.code == 2
