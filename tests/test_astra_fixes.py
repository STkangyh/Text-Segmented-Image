"""기존 val 결과 호환성과 리뷰에서 발견한 누락을 GPU 없이 검증한다."""
import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
from PIL import Image

from common.config import load_config, mask_dir
from common.runmeta import atomic_write_json, read_json, rewrites_digest
from diffusion.backends import DaamHeatmapper, HookHeatmapper
from diffusion.heatmap import aggregate, minmax, resize_heat
from diffusion.run import predict_with_word_log
from eval.evaluate import DigestMismatch, check_rewrites_consistency, load_run_meta, summarize
from rewrite.run import check_resume_meta
from tests.conftest import run_module


@pytest.mark.parametrize("method", ["C", "C_val", "C_hook", "Custom"])
@pytest.mark.parametrize("meta", [{}, {"rewrites_digest": None}, {"rewrites_path": "old"}])
def test_missing_digest_rejected(method, meta):
    with pytest.raises(DigestMismatch, match=method):
        check_rewrites_consistency({"B": {"rewrites_digest": "same"}, method: meta})


@pytest.mark.parametrize("meta", [{"method": "B"}, {"method": "C"}, {"backend": "daam"},
                                 {"backend": "hook"}, {"rewrites_path": "old"}])
def test_alias_missing_digest_rejected(meta):
    with pytest.raises(DigestMismatch, match="alias"):
        check_rewrites_consistency({"B": {"rewrites_digest": "same"}, "alias": meta})


def test_missing_run_file_rejected(tmp_path):
    cfg = load_config(overrides=[f"paths.output_root={tmp_path}"])
    atomic_write_json(mask_dir(cfg, "B") / "_run.json", {"method": "B", "rewrites_digest": "same"})
    mask_dir(cfg, "C_val").mkdir(parents=True)
    with pytest.raises(DigestMismatch, match="C_val"):
        check_rewrites_consistency(load_run_meta(cfg, ["B", "C_val"]))


def test_digest_matches_current_split(tmp_path):
    p = tmp_path / "rewrites.json"
    rw = {"items": {"image": {"noun_phrase": "red cup"}}}
    atomic_write_json(p, rw)
    digest = rewrites_digest(rw)
    metas = {"A": {}, "B": {"rewrites_digest": digest}, "C_val": {"rewrites_digest": digest}}
    check_rewrites_consistency(metas, p)
    check_rewrites_consistency(metas, tmp_path / "absent.json")
    rw["items"]["image"]["noun_phrase"] = "blue cup"
    atomic_write_json(p, rw)
    with pytest.raises(DigestMismatch, match="현재 split"):
        check_rewrites_consistency(metas, p)


def test_single_method_and_a_need_no_digest():
    check_rewrites_consistency({"A": {}, "B": {}})


def test_pair_warning_once(capsys):
    import pandas as pd
    frame = pd.DataFrame([dict(image_id="x", method=m, intersection=1, union=2, missing=False)
                          for m in ("A", "B", "C_val")])
    _, diffs = summarize(frame, {"all": ["x"], "other": ["x"]}, ["A", "B", "C_val"],
                         [["B", "A"], ["C", "B"], ["C", "A"]], 10, 0.95, 0)
    output = capsys.readouterr().out
    assert output.count("[경고] pair C-B 건너뜀: C 없음.") == 1
    assert "--set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'" in output
    assert set(diffs.pair) == {"B-A"}


def rewrite_meta():
    return dict(backend="mock", model_id="mock", prompt_version="v1", query_index=0,
                quantization=None, dtype="bfloat16", max_pixels=1003520, max_new_tokens=24)


def test_old_rewrite_meta_warns_once(capsys, tmp_path):
    meta = rewrite_meta()
    old = {k: v for k, v in meta.items() if k not in ("dtype", "max_pixels", "max_new_tokens")}
    check_resume_meta(old, meta, tmp_path / "rewrites.json")
    output = capsys.readouterr().out
    assert output.count("[경고]") == 1
    assert all(k in output for k in ("dtype", "max_pixels", "max_new_tokens"))
    check_resume_meta(meta, meta, tmp_path / "rewrites.json")
    assert not capsys.readouterr().out


@pytest.mark.parametrize("key,value", [("dtype", "float16"), ("max_pixels", 512),
                                      ("max_new_tokens", 40), ("model_revision", "new")])
def test_rewrite_new_meta_mismatch(key, value, tmp_path):
    old = dict(rewrite_meta(), model_revision="old")
    with pytest.raises(RuntimeError, match=key):
        check_resume_meta(old, dict(old, **{key: value}), tmp_path / "rewrites.json")


@pytest.mark.parametrize("all_fail", [False, True])
def test_daam_word_log_keeps_heatmap(tmp_path, all_fail):
    first = np.arange(9, dtype=np.float32).reshape(3, 3)
    class GlobalMap:
        def compute_word_heat_map(self, word):
            if word == "cup" or all_fail:
                raise ValueError("token 없음")
            return SimpleNamespace(heatmap=first)
    mapper = object.__new__(DaamHeatmapper)
    mapper.cfg = {"image_size": 4}
    mapper.torch = SimpleNamespace(
        no_grad=contextlib.nullcontext,
        Generator=lambda **_: SimpleNamespace(manual_seed=lambda _: None))
    mapper.pipe = lambda **_: None
    mapper.trace = lambda _: contextlib.nullcontext(SimpleNamespace(compute_global_heat_map=GlobalMap))
    image = Image.new("RGB", (5, 6))
    if all_fail:
        with pytest.raises(RuntimeError, match="DAAM word heatmap 실패"):
            predict_with_word_log(mapper, image, "red cup", "x", tmp_path)
    else:
        result = predict_with_word_log(mapper, image, "red cup", "x", tmp_path)
        # 이전 DAAM의 성공 단어만 합치는 연산과 픽셀 단위로 같아야 한다.
        expected = minmax(resize_heat(aggregate([resize_heat(first, (64, 64))]), (6, 5)))
        assert np.array_equal(result, expected)
    row = json.loads((tmp_path / "_words.jsonl").read_text())
    assert row["requested"] == ["red", "cup"]
    assert row["successful"] == ([] if all_fail else ["red"])
    assert [v["word"] for v in row["failed"]] == (["red", "cup"] if all_fail else ["cup"])
    assert all("token 없음" in v["error"] for v in row["failed"])


@pytest.mark.parametrize("threshold", [0.2, 0.5, 0.8])
def test_official_mask_threshold(monkeypatch, threshold):
    from sam3_seg import backends
    # GPU·torch 설치 없이 실제 predict 경로를 호출한다.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=contextlib.nullcontext))
    monkeypatch.setattr(backends, "_autocast", lambda _: contextlib.nullcontext())
    probs = np.array([[[[0.0, 0.2, 0.5], [0.50001, 0.8, 1.0]]]], dtype=np.float32)
    old_masks = probs > 0.5
    class Processor:
        def set_image(self, image):
            return {}
        def set_text_prompt(self, **kwargs):
            return {"masks": old_masks, "masks_logits": probs, "scores": np.array([0.9])}
    model = object.__new__(backends.OfficialSam3)
    model.processor, model.mask_threshold, model.dtype = Processor(), threshold, "float32"
    masks, _ = model.predict(Image.new("RGB", (3, 2)), "cup")
    assert np.array_equal(masks, (probs > threshold)[:, 0])
    if threshold == 0.5:
        assert masks.tobytes() == old_masks[:, 0].tobytes()


def test_visualize_also_checks_missing_digest(tmp_path):
    from eval.visualize import visualize
    cfg = load_config(overrides=[f"paths.output_root={tmp_path}"])
    atomic_write_json(mask_dir(cfg, "B") / "_run.json", {"rewrites_digest": "same"})
    with pytest.raises(DigestMismatch, match="C_val"):
        visualize(cfg, "random", 1, methods=("B", "C_val"))


def test_legacy_results_resume_unchanged(toy_root, tmp_path):
    args = ("--limit", "2", "--output-root", str(tmp_path), "--set", f"paths.data_root={toy_root}")
    run_module("rewrite.run", *args, "--set", "rewrite.backend=mock")
    root = tmp_path / "val"
    rw_path = root / "rewrites.json"
    rw = read_json(rw_path)
    for key in ("dtype", "max_pixels", "max_new_tokens"):
        rw["meta"].pop(key)
    atomic_write_json(rw_path, rw)
    old_rewrites = rw_path.read_bytes()
    for method in ("A", "B"):
        run_module("sam3_seg.run", *args, "--method", method, "--set", "sam3.backend=mock")
    run_module("diffusion.run", *args, "--set", "diffusion.backend=mock")
    run_module("diffusion.rethreshold", *args, "--threshold", "0.4", "--method-name", "C_val")
    # 기존 heatmap에는 단어 로그가 없었다. resume에서 이를 보충하려 재추론하면 안 된다.
    words = root / "heatmaps/C/_words.jsonl"
    assert len(words.read_text().splitlines()) == 2
    words.unlink()
    targets = [rw_path, *root.glob("masks/*/*.png"), *root.glob("heatmaps/*/*.png")]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in targets}
    output = run_module("rewrite.run", *args, "--set", "rewrite.backend=mock").stdout
    assert output.count("[경고]") == 1 and "todo=0" in output
    assert rw_path.read_bytes() == old_rewrites
    for method in ("A", "B"):
        run_module("sam3_seg.run", *args, "--method", method, "--set", "sam3.backend=mock")
    run_module("diffusion.run", *args, "--set", "diffusion.backend=mock")
    run_module("diffusion.rethreshold", *args, "--threshold", "0.4", "--method-name", "C_val")
    run_module("eval.evaluate", *args, "--method", "A", "--method", "B", "--method", "C_val",
               "--set", "eval.pairs=[[B,A],[C_val,B],[C_val,A]]", "--no-plots")
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in targets} == before
    assert not words.exists()


def test_resolved_revision_and_legacy_partial_resume(monkeypatch, toy_root, tmp_path, capsys):
    import rewrite.run as rewrite_run
    class Rewriter:
        model_revision = "checkpoint-old"
        def __call__(self, *args):
            return "cup"
    fake = Rewriter()
    monkeypatch.setattr(rewrite_run, "build_rewriter", lambda _: fake)
    args = ["rewrite.run", "--output-root", str(tmp_path), "--set", f"paths.data_root={toy_root}",
            "--set", "rewrite.backend=mock", "--limit"]
    monkeypatch.setattr(sys, "argv", [*args, "1"])
    rewrite_run.main()
    path = tmp_path / "val/rewrites.json"
    old = read_json(path)
    assert old["meta"]["model_revision"] == "checkpoint-old"
    before = path.read_bytes()
    fake.model_revision = "checkpoint-new"
    monkeypatch.setattr(sys, "argv", [*args, "2"])
    with pytest.raises(RuntimeError, match="model_revision"):
        rewrite_run.main()
    assert path.read_bytes() == before
    for key in ("model_revision", "dtype", "max_pixels", "max_new_tokens"):
        old["meta"].pop(key)
    atomic_write_json(path, old)
    capsys.readouterr()
    rewrite_run.main()
    assert capsys.readouterr().out.count("[경고]") == 1
    resumed = read_json(path)
    assert len(resumed["items"]) == 2
    assert resumed["items"]["toy_000"] == old["items"]["toy_000"]
    assert not {"model_revision", "dtype", "max_pixels", "max_new_tokens"} & resumed["meta"].keys()


def test_hook_logs_truncated_word(tmp_path):
    class Tensor:
        def permute(self, *_):
            return self
        def __getitem__(self, _):
            return self
        def to(self, *_):
            return self
    class Tokenizer:
        model_max_length = 4
        def __call__(self, text, **_):
            return SimpleNamespace(input_ids=[1, 2])
    def stop_inference(**_):
        raise RuntimeError("mock 추론 중단")
    mapper = object.__new__(HookHeatmapper)
    mapper.cfg, mapper.device, mapper.dtype = {}, "cpu", "float32"
    mapper.tokenizer = Tokenizer()
    mapper.torch = SimpleNamespace(from_numpy=lambda _: Tensor(), Generator=stop_inference)
    with pytest.raises(RuntimeError, match="mock 추론 중단"):
        predict_with_word_log(mapper, Image.new("RGB", (4, 4)), "red cup", "x", tmp_path)
    report = json.loads((tmp_path / "_words.jsonl").read_text())
    assert report["requested"] == ["red", "cup"]
    failures = {v["word"]: v["error"] for v in report["failed"]}
    assert "truncation" in failures["cup"]
    assert "mock 추론 중단" in failures["red"]
