"""한글 glyph 탐지와 두 그림 모듈의 영어 대체 라벨을 검증한다."""
from types import SimpleNamespace
import warnings

import matplotlib
from matplotlib.figure import Figure
from matplotlib.text import Text
import pandas as pd
import pytest

from common.config import load_config
from data.reasonseg import dataset_from_config
from eval import plot_font, plots, visualize


@pytest.fixture(autouse=True)
def clear_font_cache():
    plot_font.korean_font_path.cache_clear()
    yield
    plot_font.korean_font_path.cache_clear()


@pytest.mark.parametrize("has_korean", [False, True])
def test_font_checks_glyphs_and_caches(monkeypatch, has_korean):
    entries = [SimpleNamespace(name="AppleGothic", fname="missing.ttf"),
               SimpleNamespace(name="Noto Sans CJK JP", fname="cjk.ttf")]
    monkeypatch.setattr(plot_font.font_manager.fontManager, "ttflist", entries)
    calls = []

    def load_font(path):
        calls.append(path)
        return SimpleNamespace(get_char_index=lambda code: int(has_korean and path == "cjk.ttf"))

    monkeypatch.setattr(plot_font, "FT2Font", load_font)
    expected = "cjk.ttf" if has_korean else None
    assert plot_font.korean_font_path() == expected
    assert plot_font.korean_font_path() == expected
    assert calls == ["missing.ttf", "cjk.ttf"]


def test_font_requires_all_label_glyphs(monkeypatch):
    monkeypatch.setattr(plot_font.font_manager.fontManager, "ttflist",
                        [SimpleNamespace(name="NanumGothic", fname="partial.ttf")])
    monkeypatch.setattr(plot_font, "FT2Font", lambda path: SimpleNamespace(
        get_char_index=lambda code: int(code == ord("전"))))
    assert plot_font.korean_font_path() is None


def test_font_ignores_fonts_outside_candidates(monkeypatch):
    # 서버에서 모든 글자를 상자로 그리는 대체용 폰트가 골라져 영어까지 □로 나왔다.
    monkeypatch.setattr(plot_font.font_manager.fontManager, "ttflist",
                        [SimpleNamespace(name="Some Catch-all Fallback", fname="catchall.ttf")])
    calls = []

    def load_font(path):
        calls.append(path)
        return SimpleNamespace(get_char_index=lambda code: 1)

    monkeypatch.setattr(plot_font, "FT2Font", load_font)
    assert plot_font.korean_font_path() is None
    assert calls == []


@pytest.mark.parametrize("missing", ["Q", "U", "7", ":"])
def test_font_requires_latin_glyphs(monkeypatch, missing):
    monkeypatch.setattr(plot_font.font_manager.fontManager, "ttflist",
                        [SimpleNamespace(name="Noto Sans CJK KR", fname="partial.ttf")])
    monkeypatch.setattr(plot_font, "FT2Font", lambda path: SimpleNamespace(
        get_char_index=lambda code: int(code != ord(missing))))
    assert plot_font.korean_font_path() is None


def test_catch_all_font_falls_back_to_dejavu(monkeypatch):
    # 서버 재현: 한글 폰트는 없고 matplotlib 동봉 LastResort만 모든 glyph 검사를 통과한다.
    manager = plot_font.font_manager.fontManager
    dejavu = [font for font in manager.ttflist if font.name == "DejaVu Sans"]
    assert dejavu
    last_resort = plot_font.font_manager.FontEntry(fname="LastResortHE-Regular.ttf",
                                                   name="Last Resort High-Efficiency")
    monkeypatch.setattr(manager, "ttflist", [last_resort, *dejavu])
    monkeypatch.setattr(plot_font, "FT2Font", lambda path: SimpleNamespace(get_char_index=lambda code: 1))
    assert plot_font.korean_font_path() is None

    figure = Figure()
    figure.suptitle("Query: the stronger Mario")
    figure.subplots().set_title("B   IoU 0.580")
    plot_font.apply_figure_font(figure)
    files = {text.get_fontproperties().get_file() for text in figure.findobj(Text) if text.get_text()}
    expected = plot_font.font_manager.findfont("DejaVu Sans", fallback_to_default=False)
    assert files == {expected}
    assert "LastResort" not in expected


@pytest.mark.parametrize("has_korean", [False, True])
def test_figure_labels(monkeypatch, tmp_path, toy_root, has_korean):
    # 한글 폰트가 없는 CI에서도 한글 라벨 분기를 검증한다. 영어 분기는 실제 저장한다.
    font_path = plot_font.font_manager.findfont("DejaVu Sans") if has_korean else None
    monkeypatch.setattr(plot_font, "korean_font_path", lambda: font_path)
    monkeypatch.setattr(plots, "korean_font_path", lambda: font_path)
    monkeypatch.setattr(visualize, "korean_font_path", lambda: font_path)
    saved = []
    savefig = Figure.savefig

    def capture(figure, *args, **kwargs):
        saved.append([text.get_text() for text in figure.findobj(Text)])
        if not has_korean:
            return savefig(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    if has_korean:
        monkeypatch.setattr(Figure, "tight_layout", lambda *args, **kwargs: None)
    results = pd.DataFrame([
        {"subset": subset, "method": "B", "n": 2,
         "gIoU": 50, "gIoU_lo": 40, "gIoU_hi": 60}
        for subset in plots.SUBSET_LABEL
    ])
    cfg = load_config(overrides=[f"paths.data_root={toy_root}"])
    sample = next(iter(dataset_from_config(cfg)))
    with matplotlib.rc_context({"font.family": "DejaVu Sans"}), warnings.catch_warnings():
        warnings.filterwarnings("error", category=UserWarning, message="Glyph .*missing from font")
        plots.plot_metric(results, "gIoU", tmp_path / "metric.png", "ReasonSeg gIoU")
        visualize.draw(sample, {}, {}, "red box", None, tmp_path / "qualitative.png", ("B",))
    labels = plots.SUBSET_LABEL if has_korean else plots.SUBSET_LABEL_EN
    for subset in ("all", "type:location", "type:function", "type:negation", "type:part", "type:other"):
        assert f"{labels[subset]}\n(n=2)" in saved[0]
    assert ("B (mask 없음)" if has_korean else "B (no mask)") in saved[1]
    if not has_korean:
        assert (tmp_path / "metric.png").is_file()
        assert (tmp_path / "qualitative.png").is_file()
