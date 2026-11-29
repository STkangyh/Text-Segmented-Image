"""모델 없이 검증 가능한 부품들: SAM3 instance 합치기, heatmap 후처리, prompt 정리, resume 규칙."""
import numpy as np
import pytest

from common.runmeta import prepare_run_meta, rewrites_digest
from diffusion.heatmap import aggregate, binarize, content_words, otsu_threshold, token_positions
from rewrite.prompts import build_prompt, clean_noun_phrase
from sam3_seg.backends import select_mask


# ---------------------------------------------------------------- SAM 3 instance 선택
def _inst():
    m = np.zeros((3, 4, 4), bool)
    m[0, 0, 0] = m[1, 1, 1] = m[2, 2, 2] = True
    return m, np.array([0.9, 0.6, 0.2], np.float32)


def test_select_union_above_threshold():
    m, s = _inst()
    out = select_mask(m, s, (4, 4), 0.5, "union", "top1")
    assert out[0, 0] and out[1, 1] and not out[2, 2]


def test_select_top1_and_fallbacks():
    m, s = _inst()
    assert select_mask(m, s, (4, 4), 0.5, "top1", "top1").sum() == 1
    assert select_mask(m, s, (4, 4), 0.95, "union", "top1")[0, 0]          # 없으면 최고점 1개
    assert not select_mask(m, s, (4, 4), 0.95, "union", "empty").any()     # 또는 빈 mask
    assert not select_mask(np.zeros((0, 4, 4), bool), np.zeros(0), (4, 4)).any()


# ---------------------------------------------------------------- rewrite
def test_clean_noun_phrase():
    assert clean_noun_phrase('Answer: "Red Umbrella".\nbecause ...') == "red umbrella"
    assert clean_noun_phrase("  the dog  ") == "the dog"
    assert clean_noun_phrase("") == ""
    assert "{query}" not in build_prompt("what is used to cut?", "v1")
    with pytest.raises(KeyError):
        build_prompt("q", "v999")


# ---------------------------------------------------------------- diffusion 후처리
class FakeTokenizer:
    """CLIP처럼 단어 단위로 자르되, 6글자 넘는 단어는 2 token으로 나뉘는 가짜 tokenizer."""
    class _Out:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text, add_special_tokens=False, **_):
        ids = []
        for w in text.split():
            ids += [1, 2] if len(w) > 6 else [1]
        return self._Out(ids)


def test_content_words_and_token_positions():
    assert content_words("the handle of a cup") == ["handle", "cup"]
    assert content_words("the") == ["the"]
    pos = token_positions(FakeTokenizer(), "{phrase}", "the steering wheel")
    # <sot>=0, the=1, steering=2,3 (8글자→2 token), wheel=4
    assert pos == {"steering": [2, 3], "wheel": [4]}
    pos2 = token_positions(FakeTokenizer(), "a photo of {phrase}", "dog")
    assert pos2 == {"dog": [4]}   # sot + a, photo, of → offset 4


def test_otsu_separates_bimodal():
    heat = np.concatenate([np.full(500, 0.1), np.full(500, 0.8)])
    t = otsu_threshold(heat)
    assert 0.1 < t <= 0.8
    assert binarize(heat, "otsu").sum() == 500
    assert binarize(heat, 0.05).all()


def test_aggregate_normalizes_each_word():
    a = np.array([[0.0, 1.0]])
    b = np.array([[0.0, 100.0]])        # scale이 달라도 같은 기여
    assert np.allclose(aggregate([a, b]), [[0, 1]])
    assert np.allclose(aggregate([a, 1 - a], "max"), [[1, 1]])


# ---------------------------------------------------------------- resume / digest 규칙
def test_rewrites_digest_ignores_meta_and_order():
    r1 = {"meta": {"x": 1}, "items": {"a": {"noun_phrase": "dog", "raw_output": "1"},
                                      "b": {"noun_phrase": "cat"}}}
    r2 = {"meta": {"x": 2}, "items": {"b": {"noun_phrase": "cat"}, "a": {"noun_phrase": "dog"}}}
    r3 = {"meta": {}, "items": {"a": {"noun_phrase": "dogs"}, "b": {"noun_phrase": "cat"}}}
    assert rewrites_digest(r1) == rewrites_digest(r2) != rewrites_digest(r3)


def test_resume_refuses_changed_settings(tmp_path):
    prepare_run_meta(tmp_path, {"method": "C", "backend": "hook", "settings": {"threshold": "otsu"}})
    prepare_run_meta(tmp_path, {"method": "C", "backend": "hook", "settings": {"threshold": "otsu"}})
    with pytest.raises(RuntimeError):
        prepare_run_meta(tmp_path, {"method": "C", "backend": "hook", "settings": {"threshold": 0.4}})
    prepare_run_meta(tmp_path, {"method": "C", "backend": "hook", "settings": {"threshold": 0.4}}, force=True)


def test_sam3_autocast_dtype():
    import contextlib

    import pytest
    torch = pytest.importorskip("torch")
    from sam3_seg.backends import _autocast
    ctx = _autocast("float32")
    assert isinstance(ctx, contextlib.nullcontext)
    if not torch.cuda.is_available():
        assert isinstance(_autocast("bfloat16"), contextlib.nullcontext)
    with pytest.raises(ValueError):
        _autocast("int8")


def test_sam3_candidate_keep_matches_select_mask():
    """후보만 남겨도 select_mask 결과가 모든 instance를 썼을 때와 같아야 한다 (A·B 공통 규칙 유지)."""
    import numpy as np
    import pytest
    torch = pytest.importorskip("torch")
    from sam3_seg.backends import candidate_keep, select_mask
    rng = np.random.default_rng(0)
    hw = (6, 7)
    cases = [rng.uniform(0, 1, 20), rng.uniform(0, 0.4, 20), np.zeros(0), np.zeros(5),
             np.array([0.0, 0.5, 0.3, 0.5, 0.0]),      # threshold 경계와 동점
             np.array([0.0, 0.2, 0.2, 0.1])]           # threshold 미만 동점 → top1 fallback
    for probs_np in cases:
        probs_np = probs_np.astype(np.float32)
        masks = rng.uniform(size=(len(probs_np), *hw)) > 0.5
        probs = torch.tensor(probs_np)[None]      # 공식 head 출력처럼 (1, Q)
        old = probs_np > 0                         # 이전: processor가 score > 0 만 넘김
        for thr in (0.5, 0.0):
            for combine in ("union", "top1"):
                for fallback in ("top1", "empty"):
                    keep = candidate_keep(probs, thr, fallback)[0].numpy()
                    ref = select_mask(masks[old], probs_np[old], hw, thr, combine, fallback)
                    sub = select_mask(masks[keep], probs_np[keep], hw, thr, combine, fallback)
                    assert np.array_equal(ref, sub), (probs_np, thr, combine, fallback)


def test_to_numpy_keeps_bool():
    import pytest
    torch = pytest.importorskip("torch")
    from sam3_seg.backends import _to_numpy
    assert _to_numpy(torch.ones(2, 3, dtype=torch.bool)).dtype == bool
