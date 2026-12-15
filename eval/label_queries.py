"""query 유형 라벨 초안 생성 → labels.csv

python -m eval.label_queries --split val

keyword 규칙으로 auto_type 을 채우고, query_type 은 처음엔 auto_type 과 같게 둔다.
팀원3이 query_type 열을 직접 검수·수정한다. 다시 실행해도 기존 query_type / note 는 보존된다.

유형: location(위치) / function(용도·상식) / negation(부정문) / part(부분) / other(기타)
여러 개가 걸리면 우선순위 negation > part > location > function > other 로 하나만.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from common.config import base_arg_parser, config_from_args
from data.reasonseg import dataset_from_config

QUERY_TYPES = ["location", "function", "negation", "part", "other"]
QUERY_TYPE_KO = {"location": "위치", "function": "용도·상식", "negation": "부정문",
                 "part": "부분", "other": "기타"}

_RULES = [  # 우선순위 순서
    ("negation", r"\b(not|no|without|never|neither|nor|except|unlike|other than|"
                 r"isn't|aren't|doesn't|don't|wasn't|weren't|cannot|can't)\b|n't\b"),
    ("part", r"\b(part|parts|portion|section|component|components|piece|segment)\b"),
    ("location", r"\b(left|right|top|bottom|front|behind|back|above|below|under|underneath|beneath|"
                 r"next to|beside|near|nearest|closest|farthest|furthest|between|middle|center|centre|"
                 r"corner|foreground|background|inside|outside|on top of|leftmost|rightmost)\b"),
    ("function", r"\b(use|used|using|useful|purpose|function|designed|serve|serves|help|helps|"
                 r"allow|allows|provide|provides|protect|protects|prevent|prevents|suitable|"
                 r"typically|usually|commonly|often|in order to|responsible|can be|could be)\b"),
]
_COMPILED = [(t, re.compile(p, re.IGNORECASE)) for t, p in _RULES]


def auto_label(query: str) -> str:
    for t, pat in _COMPILED:
        if pat.search(query):
            return t
    return "other"


def build_labels(samples, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = [dict(image_id=s.image_id, query=s.query, is_sentence=s.is_sentence,
                 auto_type=auto_label(s.query)) for s in samples]
    df = pd.DataFrame(rows)
    df["query_type"] = df["auto_type"]
    df["note"] = ""
    if existing is not None and len(existing):
        keep = existing.set_index("image_id")
        for col in ("query_type", "note"):
            if col in keep.columns:
                m = df["image_id"].map(keep[col])
                df[col] = m.where(m.notna(), df[col])
        changed_query = df["image_id"].map(keep["query"]).fillna(df["query"]) != df["query"]
        if changed_query.any():
            print(f"[warn] 기존 labels.csv와 query가 다른 행 {int(changed_query.sum())}개 "
                  "(query_index 변경?) → 해당 행은 수동 라벨을 다시 확인하세요.")
    return df


def main():
    ap = base_arg_parser(__doc__)
    args = ap.parse_args()
    cfg = config_from_args(args)
    out = Path(cfg["paths"]["labels"])
    existing = pd.read_csv(out, dtype={"image_id": str}, keep_default_na=False) if out.exists() else None
    df = build_labels(list(dataset_from_config(cfg)), existing)
    bad = set(df["query_type"]) - set(QUERY_TYPES)
    if bad:
        print(f"[warn] 알 수 없는 query_type 값: {bad} (허용: {QUERY_TYPES})")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"labels → {out}  ({len(df)} rows)")
    print(df["query_type"].value_counts().rename(index=QUERY_TYPE_KO).to_string())


if __name__ == "__main__":
    main()
