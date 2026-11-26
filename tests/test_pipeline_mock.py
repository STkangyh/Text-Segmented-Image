"""mock backend로 실제 entry point(python -m ...)를 순서대로 실행하는 GPU 없는 smoke test.

검증: 팀원 간 파일 인터페이스, 이미지 단위 resume, B/C가 같은 rewrites를 읽는지, eval까지 연결.
"""
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tests.conftest import run_module


@pytest.fixture()
def common(toy_root, tmp_path):
    return ["--limit", "5", "--output-root", str(tmp_path), "--set", f"paths.data_root={toy_root}"]


def test_full_mock_pipeline(common, tmp_path):
    split = tmp_path / "val"
    run_module("rewrite.run", *common, "--set", "rewrite.backend=mock")
    rw = json.loads((split / "rewrites.json").read_text())
    assert len(rw["items"]) == 5 and rw["meta"]["backend"] == "mock"

    run_module("sam3_seg.run", "--method", "A", *common, "--set", "sam3.backend=mock")
    run_module("sam3_seg.run", "--method", "B", *common, "--set", "sam3.backend=mock")
    run_module("diffusion.run", *common, "--set", "diffusion.backend=mock")

    for m in "ABC":
        pngs = sorted((split / "masks" / m).glob("*.png"))
        assert len(pngs) == 5
        arr = np.array(Image.open(pngs[0]))
        assert arr.dtype == np.uint8 and set(np.unique(arr)) <= {0, 255}
    assert len(list((split / "heatmaps" / "C").glob("*.png"))) == 5

    runB = json.loads((split / "masks/B/_run.json").read_text())
    runC = json.loads((split / "masks/C/_run.json").read_text())
    assert runB["rewrites_digest"] == runC["rewrites_digest"]
    assert "rewrites_digest" not in json.loads((split / "masks/A/_run.json").read_text())

    run_module("eval.label_queries", *common)
    out = run_module("eval.evaluate", *common, "--no-plots")
    assert "gIoU" in out.stdout
    res = pd.read_csv(split / "results" / "results.csv")
    assert set(res.method) == {"A", "B", "C"}

    # threshold 재조정 (GPU 불필요)
    run_module("diffusion.rethreshold", *common, "--sweep", "0.3", "otsu")
    assert len(list((split / "masks" / "C_t030").glob("*.png"))) == 5


def test_resume_skips_existing(common, tmp_path):
    run_module("rewrite.run", *common, "--set", "rewrite.backend=mock")
    run_module("sam3_seg.run", "--method", "A", *common, "--set", "sam3.backend=mock")
    target = tmp_path / "val/masks/A/toy_000.png"
    before = target.stat().st_mtime_ns
    (tmp_path / "val/masks/A/toy_004.png").unlink()          # 세션이 끊겨 1장 덜 된 상황
    out = run_module("sam3_seg.run", "--method", "A", *common, "--set", "sam3.backend=mock")
    assert "'done': 1" in out.stdout and "'skipped': 4" in out.stdout
    assert target.stat().st_mtime_ns == before


def test_b_requires_complete_rewrites(common, tmp_path):
    run_module("rewrite.run", "--limit", "2", *common[2:], "--set", "rewrite.backend=mock")
    with pytest.raises(AssertionError, match="rewrites.json에 없는 이미지"):
        run_module("sam3_seg.run", "--method", "B", *common, "--set", "sam3.backend=mock")


def test_rewrite_refuses_mixed_quantization(common, tmp_path):
    """4-bit로 만든 rewrites.json에 bf16 설정으로 이어 붙이려 하면 모델을 올리기 전에 멈춘다."""
    run_module("rewrite.run", *common, "--set", "rewrite.backend=mock")
    p = tmp_path / "val" / "rewrites.json"
    data = json.loads(p.read_text())
    data["meta"].update(backend="qwen", model_id="Qwen/Qwen2.5-VL-7B-Instruct", quantization="4bit")
    p.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="quantization"):
        run_module("rewrite.run", *common, "--set", "rewrite.quantization=null")
    # 같은 설정이면 모두 끝난 상태라 모델을 불러오지 않고 통과
    out = run_module("rewrite.run", *common, "--set", "rewrite.quantization=4bit")
    assert "todo=0" in out.stdout
