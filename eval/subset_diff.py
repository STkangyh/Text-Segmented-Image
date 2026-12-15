"""보조 비교: C_val − B 의 gIoU 격차가 subset에 따라 다른가 (TEST_PLAN.md 4절).

    python -m eval.subset_diff --split val
    python -m eval.subset_diff --split test

입력: `results/per_image.csv` (eval.evaluate 결과)와 `labels.csv`.
비교 두 개: Δ(function) − Δ(part), Δ(short) − Δ(long). Δ = gIoU(C_val) − gIoU(B).
판단: 보조 비교가 두 개이므로 Bonferroni로 97.5% CI가 0을 포함하지 않을 때만 "다르다"로 표시한다.
두 subset 중 하나라도 MIN_N_FOR_SIG 장 미만이면 판단하지 않는다.
출력: `results/subset_diffs.csv`, `results/type_by_length.csv`.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common.config import base_arg_parser, config_from_args
from eval.bootstrap import stratified_bootstrap_delta_diff
from eval.evaluate import MIN_N_FOR_SIG

# (이름, 기준 열, X 값, Y 값). 기준 열 "length" 는 is_sentence 로 만든다.
COMPARISONS = [("type", "query_type", "function", "part"),
               ("length", "length", "short", "long")]
CIS = (0.95, 0.975)   # 97.5% = Bonferroni (0.05 / 비교 2개)


def load_inputs(per_image_path, labels_path) -> pd.DataFrame:
    per = pd.read_csv(per_image_path, dtype={"image_id": str})
    if per.duplicated(["method", "image_id"]).any():
        raise ValueError(f"{per_image_path} 에 같은 (method, image_id) 행이 두 번 이상 있습니다")
    if per.groupby("image_id")["is_sentence"].nunique().gt(1).any():
        raise ValueError(f"{per_image_path} 에서 같은 이미지의 is_sentence 가 방법마다 다릅니다")
    lab = pd.read_csv(labels_path, dtype={"image_id": str}, keep_default_na=False)
    if lab["image_id"].duplicated().any():
        raise ValueError(f"{labels_path} 에 중복된 image_id 가 있습니다")
    ids = per["image_id"].unique()
    unlabeled = sorted(set(ids) - set(lab["image_id"]))
    if unlabeled:
        raise ValueError(f"labels.csv에 없는 이미지 {len(unlabeled)}개 (예: {unlabeled[:3]}). 라벨을 먼저 채운다")
    per = per.merge(lab[["image_id", "query_type"]], on="image_id", how="left")
    per["length"] = per["is_sentence"].map(lambda v: "long" if str(v).lower() == "true" else "short")
    return per


def _arrays(per: pd.DataFrame, method: str, ids: list[str]):
    d = per[per["method"] == method].set_index("image_id")
    missing = [i for i in ids if i not in d.index]
    if missing:
        raise ValueError(f"{method}: per_image.csv 에 없는 이미지 {len(missing)}개")
    d = d.loc[ids]
    return d["intersection"].values, d["union"].values


def compare(per: pd.DataFrame, a: str = "C_val", b: str = "B", n_boot: int = 1000,
            seed: int = 0) -> pd.DataFrame:
    for m in (a, b):
        if m not in set(per["method"]):
            raise ValueError(f"per_image.csv 에 {m} 결과가 없습니다")
    ids_a = set(per.loc[per["method"] == a, "image_id"])
    ids_b = set(per.loc[per["method"] == b, "image_id"])
    if ids_a != ids_b:
        raise ValueError(f"{a}와 {b}의 이미지 집합이 다릅니다 ({len(ids_a ^ ids_b)}개 차이)")
    base = per[per["method"] == a]
    rows = []
    for name, col, xv, yv in COMPARISONS:
        xs = sorted(base.loc[base[col] == xv, "image_id"])
        ys = sorted(base.loc[base[col] == yv, "image_id"])
        row = dict(comparison=name, pair=f"{a}-{b}", x=xv, n_x=len(xs), y=yv, n_y=len(ys))
        if xs and ys:
            r = stratified_bootstrap_delta_diff(_arrays(per, a, xs), _arrays(per, b, xs),
                                                _arrays(per, a, ys), _arrays(per, b, ys),
                                                n_boot=n_boot, cis=CIS, seed=seed)
            row.update({k: 100 * v for k, v in r.items()})
            judged = min(len(xs), len(ys)) >= MIN_N_FOR_SIG
            row["judged"] = judged
            row["differs"] = judged and not (r["ci975_lo"] <= 0 <= r["ci975_hi"])
        else:
            print(f"[warn] {name}: {xv} {len(xs)}장, {yv} {len(ys)}장 → 계산하지 않음")
            row.update(judged=False, differs=False)
        rows.append(row)
    return pd.DataFrame(rows)


def type_by_length(per: pd.DataFrame, method: str) -> pd.DataFrame:
    d = per[per["method"] == method]
    return pd.crosstab(d["query_type"].fillna("(없음)"), d["length"], margins=True, margins_name="합계")


def format_table(res: pd.DataFrame) -> str:
    lines = [f"보조 비교 (Δ = gIoU 차이, %p). 판단 = 97.5% CI가 0을 포함하지 않음, 양쪽 n>={MIN_N_FOR_SIG}"]
    for r in res.to_dict("records"):
        if pd.isna(r.get("diff", float("nan"))):
            lines.append(f"  {r['comparison']}: 계산하지 않음 (n {r['n_x']}/{r['n_y']})")
            continue
        verdict = (("다르다" if r["differs"] else "차이를 확인하지 못함") if r["judged"]
                   else f"판단 안 함 (n<{MIN_N_FOR_SIG})")
        lines.append(
            f"  {r['comparison']}: Δ({r['x']}, n={r['n_x']}) {r['delta_x']:.2f}"
            f" − Δ({r['y']}, n={r['n_y']}) {r['delta_y']:.2f} = {r['diff']:.2f}"
            f"  95% [{r['ci950_lo']:.2f}, {r['ci950_hi']:.2f}]"
            f"  97.5% [{r['ci975_lo']:.2f}, {r['ci975_hi']:.2f}]  → {verdict}")
    return "\n".join(lines)


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--a", default="C_val", help="Δ = gIoU(a) − gIoU(b) 의 a (기본 C_val)")
    ap.add_argument("--b", default="B", help="Δ 의 b (기본 B)")
    ap.add_argument("--per-image", default=None, help="기본: <results_dir>/per_image.csv")
    args = ap.parse_args()
    cfg = config_from_args(args)
    out = Path(cfg["paths"]["results_dir"])
    per = load_inputs(args.per_image or out / "per_image.csv", cfg["paths"]["labels"])
    ecfg = cfg["eval"]
    res = compare(per, args.a, args.b, n_boot=ecfg["n_bootstrap"], seed=ecfg["seed"])
    tab = type_by_length(per, args.a)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "subset_diffs.csv", index=False)   # 반올림하지 않는다 (0 근처 CI 판정과 어긋나 보이지 않게)
    tab.to_csv(out / "type_by_length.csv")
    print(format_table(res))
    print("\n유형 × 길이 (이미지 수)\n" + tab.to_string())
    print(f"\n저장: {out / 'subset_diffs.csv'}, {out / 'type_by_length.csv'}")


if __name__ == "__main__":
    main()
