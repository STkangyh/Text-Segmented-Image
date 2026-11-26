"""유형별 gIoU / cIoU grouped bar chart (95% CI error bar).

색은 방법(entity)에 고정: A=blue, B=orange, C=aqua, 그 외 방법은 다음 slot 순서.
subset 개수가 바뀌어도 방법별 색은 바뀌지 않는다.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# categorical slot 순서 (light mode, 검증된 기본 palette)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
FIXED = {"A": 0, "B": 1, "C": 2}
INK = "#1f1f1e"
INK_2 = "#5f5e5a"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"

SUBSET_LABEL = {
    "all": "전체", "type:location": "위치", "type:function": "용도·상식", "type:negation": "부정문",
    "type:part": "부분", "type:other": "기타", "length:short": "short query", "length:long": "long query",
}


def method_colors(methods: list[str]) -> dict[str, str]:
    colors, nxt = {}, 3
    for m in methods:
        if m in FIXED:
            colors[m] = SERIES[FIXED[m]]
        else:
            colors[m] = SERIES[nxt % len(SERIES)]
            nxt += 1
    return colors


def _font():
    # 한글 라벨용 폰트: 있는 것 중 첫 번째 사용 (없으면 기본 폰트, 한글이 네모로 보일 수 있음)
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ["AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR",
                 "Noto Sans KR", "Malgun Gothic"]:
        if cand in names:
            plt.rcParams["font.family"] = cand
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_metric(results: pd.DataFrame, metric: str, out_path: str | Path, title: str) -> None:
    _font()
    df = results[results["subset"].str.startswith(("all", "type:"))].copy()
    if df.empty:
        return
    subsets = list(dict.fromkeys(df["subset"]))
    methods = list(dict.fromkeys(df["method"]))
    colors = method_colors(methods)
    n_m = len(methods)
    group_w = 0.8
    bar_w = group_w / n_m

    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(subsets) + 2), 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for j, m in enumerate(methods):
        sub = df[df["method"] == m].set_index("subset").reindex(subsets)
        xs = [i - group_w / 2 + bar_w * (j + 0.5) for i in range(len(subsets))]
        vals = sub[metric].values
        lo = vals - sub[f"{metric}_lo"].values
        hi = sub[f"{metric}_hi"].values - vals
        # 막대 사이 2px 정도의 surface gap (edgecolor=surface)
        ax.bar(xs, vals, width=bar_w, color=colors[m], edgecolor=SURFACE, linewidth=1.5,
               label=m, zorder=2)
        ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor=INK_2, elinewidth=1,
                    capsize=2.5, zorder=3)
    ns = df.drop_duplicates("subset").set_index("subset")["n"].reindex(subsets)
    ax.set_xticks(range(len(subsets)))
    ax.set_xticklabels([f"{SUBSET_LABEL.get(s, s)}\n(n={int(n)})" for s, n in zip(subsets, ns)],
                       color=INK, fontsize=9)
    ax.set_ylabel(f"{metric} (%)", color=INK_2, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK_2, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    # 범례는 plot 영역 밖(제목 줄 오른쪽)에 두어 CI 막대와 겹치지 않게
    ax.legend(frameon=False, ncol=n_m, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              fontsize=9, labelcolor=INK, borderaxespad=0.2)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
