"""heatmap 후처리 (backend 공통, torch 불필요): 단어 선택, token 위치, 정규화, threshold."""
from __future__ import annotations

import numpy as np
from PIL import Image

STOPWORDS = {
    "a", "an", "the", "of", "on", "in", "at", "to", "for", "with", "and", "or", "by", "from",
    "its", "their", "his", "her", "this", "that", "these", "those", "some", "any", "is", "are",
}


def content_words(phrase: str) -> list[str]:
    """phrase에서 heatmap을 구할 단어 (불용어 제외). 전부 불용어면 전체 단어."""
    words = [w.strip(".,;:!?\"'") for w in phrase.split()]
    words = [w for w in words if w]
    content = [w for w in words if w.lower() not in STOPWORDS]
    return content or words


def token_positions(tokenizer, template: str, phrase: str, max_len: int = 77) -> dict[str, list[int]]:
    """prompt = template.format(phrase=phrase) 에서 phrase의 content word별 token index.

    CLIP BPE는 공백 단위로 단어를 자르므로 단어 하나를 따로 tokenize한 결과가 문장 안에서와 같다.
    index 0 은 <|startoftext|>.
    """
    if "{phrase}" not in template:
        raise ValueError("prompt_template 에 {phrase} 가 있어야 합니다")
    prefix = template.split("{phrase}")[0]
    offset = 1 + (len(tokenizer(prefix, add_special_tokens=False).input_ids) if prefix.strip() else 0)
    keep = set(content_words(phrase))
    out: dict[str, list[int]] = {}
    for w in [x.strip(".,;:!?\"'") for x in phrase.split()]:
        if not w:
            continue
        n = len(tokenizer(w, add_special_tokens=False).input_ids)
        idx = [i for i in range(offset, offset + n) if i < max_len - 1]
        if w in keep and idx:
            out.setdefault(w, []).extend(idx)
        offset += n
    return out


def minmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


def aggregate(maps: list[np.ndarray], how: str = "mean") -> np.ndarray:
    """단어별 heatmap(같은 크기)을 하나로. 각 map을 먼저 [0,1] 정규화해서 단어 간 scale 차이를 없앤다."""
    if not maps:
        raise ValueError("합칠 heatmap이 없습니다")
    stack = np.stack([minmax(m) for m in maps])
    return stack.max(0) if how == "max" else stack.mean(0)


def resize_heat(heat: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    img = Image.fromarray(np.asarray(heat, dtype=np.float32))
    return np.array(img.resize((hw[1], hw[0]), Image.BILINEAR), dtype=np.float32)


def otsu_threshold(heat: np.ndarray, bins: int = 256) -> float:
    """[0,1] heatmap의 Otsu threshold (class 간 분산 최대)."""
    hist, edges = np.histogram(np.clip(heat, 0, 1), bins=bins, range=(0, 1))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    mu0 = m0 / np.maximum(w0, 1e-12)
    mu1 = (m0[-1] - m0) / np.maximum(w1, 1e-12)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(edges[int(np.argmax(between)) + 1])


def binarize(heat: np.ndarray, threshold) -> np.ndarray:
    """heat: [0,1] 정규화된 map. threshold: 'otsu' 또는 숫자."""
    t = otsu_threshold(heat) if str(threshold).lower() == "otsu" else float(threshold)
    return heat >= t
