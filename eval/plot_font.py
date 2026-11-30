"""그림에 쓸 한글 폰트를 확인하고, 없으면 영어 폰트로 대체한다."""
import string
from functools import lru_cache

from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from matplotlib.text import Text


FONT_CANDIDATES = (
    "AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR",
    "Noto Sans KR", "Malgun Gothic", "Noto Sans CJK JP", "Noto Sans CJK SC",
)
# 현재 그림 라벨에 필요한 한글을 모두 확인한다.
HANGUL_LABELS = "전체위치용도상식부정문부분기타없음"
# query·제목은 영어이므로 영문 대·소문자, 숫자, 제목에 쓰는 구두점도 있어야 한다.
LATIN_LABELS = string.ascii_letters + string.digits + ":()[]=,.-'"


@lru_cache(maxsize=1)
def korean_font_path() -> str | None:
    """프로세스에서 한 번만 조사하고 실제 glyph가 있는 폰트 파일을 반환한다.

    FONT_CANDIDATES에 있는 폰트만 본다. 이름을 가리지 않고 훑으면 모든 글자를
    상자 glyph로 그리는 대체용 폰트가 glyph 검사를 통과해 영어까지 □로 나온다.
    """
    priority = {name: i for i, name in enumerate(FONT_CANDIDATES)}
    fonts = sorted((font for font in font_manager.fontManager.ttflist if font.name in priority),
                   key=lambda font: priority[font.name])
    for entry in fonts:
        try:
            font = FT2Font(entry.fname)
            if all(font.get_char_index(ord(char)) for char in set(HANGUL_LABELS + LATIN_LABELS)):
                return entry.fname
        except (OSError, RuntimeError):
            # 읽을 수 없는 폰트는 건너뛰고 다음 후보를 확인한다.
            continue
    return None


def apply_figure_font(figure) -> None:
    """폰트 파일을 직접 지정하되 각 Text의 크기와 굵기 등은 유지한다."""
    path = korean_font_path()
    if path is None:
        path = font_manager.findfont("DejaVu Sans", fallback_to_default=False)
    for text in figure.findobj(Text):
        properties = text.get_fontproperties().copy()
        properties.set_file(path)
        text.set_fontproperties(properties)
