"""평가: gIoU·cIoU + 유형별 집계 + bootstrap CI + paired 차이 → results/

python -m eval.evaluate --split val [--method A --method B ...] [--no-plots]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common.config import base_arg_parser, config_from_args, mask_dir
from common.mask_io import load_mask
from common.runmeta import load_rewrites, read_json, rewrites_digest
from data.reasonseg import dataset_from_config
from eval.bootstrap import bootstrap_ci, paired_bootstrap_diff
from eval.metrics import ciou, giou, intersect_union, per_image_iou


MIN_N_FOR_SIG = 10   # 이보다 작은 subset은 CI가 불안정하므로 유의 표시(*)를 하지 않는다


class DigestMismatch(RuntimeError):
    pass


def load_run_meta(cfg: dict, methods: list[str]) -> dict[str, dict]:
    metas = {}
    for m in methods:
        p = mask_dir(cfg, m) / "_run.json"
        metas[m] = read_json(p) if p.exists() else {}
    return metas


def check_rewrites_consistency(metas: dict[str, dict], rewrites_path: str | Path | None = None) -> None:
    """rewrites 입력을 쓰는 방법들의 digest와 현재 split의 파일을 대조한다."""
    # B 또는 C로 시작하는 폴더는 메타가 없어도 rewrites 사용으로 판단한다.
    # 별칭 폴더는 method=B/C*, backend=daam/hook, rewrites_path 키 또는 digest로 판단한다.
    def uses_rewrites(name, meta):
        method = str(meta.get("method", ""))
        return (name == "B" or name.startswith("C") or method == "B" or method.startswith("C")
                or meta.get("backend") in ("daam", "hook")
                or "rewrites_path" in meta or "rewrites_digest" in meta)

    users = {m: v for m, v in metas.items() if uses_rewrites(m, v)}
    missing = [m for m, v in users.items() if not v.get("rewrites_digest")]
    if len(users) >= 2 and missing:
        raise DigestMismatch("rewrites를 쓰는 방법의 _run.json 또는 rewrites_digest가 없습니다: "
                             + ", ".join(missing))
    digests = {m: v["rewrites_digest"] for m, v in users.items() if v.get("rewrites_digest")}
    if len(set(digests.values())) > 1:
        raise DigestMismatch(
            "방법별 rewrites digest가 다릅니다. 같은 rewrites.json으로 생성한 결과를 사용하세요.\n"
            + "\n".join(f"  {m}: {d[:16]}" for m, d in digests.items()))
    if rewrites_path is not None and Path(rewrites_path).is_file() and digests:
        current = rewrites_digest(load_rewrites(rewrites_path))
        stale = [m for m, digest in digests.items() if digest != current]
        if stale:
            raise DigestMismatch(f"현재 split의 {rewrites_path}와 rewrites digest가 다릅니다: "
                                 + ", ".join(stale))


def compute_per_image(cfg: dict, samples, methods: list[str], missing_policy: str = "empty") -> pd.DataFrame:
    rows = []
    n_resized = 0
    for s in samples:
        gt = s.load_gt()
        for m in methods:
            p = mask_dir(cfg, m) / f"{s.image_id}.png"
            if p.exists():
                pred = load_mask(p)
                if pred.shape != gt.shape:  # 규칙 위반이지만 평가는 진행 (check_masks에서 잡을 것)
                    n_resized += 1
                    pred = np.array(Image.fromarray(pred.astype(np.uint8) * 255).resize(
                        (gt.shape[1], gt.shape[0]), Image.NEAREST)) > 127
                missing = False
            else:
                if missing_policy == "error":
                    raise FileNotFoundError(p)
                pred = np.zeros_like(gt, dtype=bool)
                missing = True
            inter, union = intersect_union(pred, gt)
            rows.append(dict(image_id=s.image_id, method=m, intersection=inter, union=union,
                             missing=missing, is_sentence=s.is_sentence))
    if n_resized:
        print(f"[warn] 원본과 크기가 다른 mask {n_resized}개를 nearest resize 해서 평가했습니다")
    df = pd.DataFrame(rows)
    df["iou"] = per_image_iou(df["intersection"].values, df["union"].values)
    return df


def subsets_of(per_image: pd.DataFrame, labels: pd.DataFrame | None) -> dict[str, list[str]]:
    ids = list(dict.fromkeys(per_image["image_id"]))
    out = {"all": ids}
    if labels is not None:
        lab = labels.set_index("image_id")["query_type"]
        for t in ["location", "function", "negation", "part", "other"]:
            sel = [i for i in ids if lab.get(i) == t]
            if sel:
                out[f"type:{t}"] = sel
        unlabeled = [i for i in ids if i not in lab.index]
        if unlabeled:
            print(f"[warn] labels.csv에 없는 이미지 {len(unlabeled)}개 → 유형별 집계에서 제외")
    sent = per_image.drop_duplicates("image_id").set_index("image_id")["is_sentence"]
    for name, flag in (("length:short", False), ("length:long", True)):
        sel = [i for i in ids if bool(sent[i]) == flag]
        if sel and len(sel) < len(ids):
            out[name] = sel
    return out


def summarize(per_image: pd.DataFrame, subsets: dict[str, list[str]], methods: list[str],
              pairs: list[list[str]], n_boot: int, ci: float, seed: int):
    valid_pairs = []
    for a, b in pairs:
        missing = [m for m in (a, b) if m not in methods]
        if missing:
            print(f"[경고] pair {a}-{b} 건너뜀: {', '.join(missing)} 없음. "
                  "C_val을 비교하려면 --set 'eval.pairs=[[B,A],[C_val,B],[C_val,A]]'")
        else:
            valid_pairs.append((a, b))
    res_rows, diff_rows = [], []
    by_m = {m: per_image[per_image["method"] == m].set_index("image_id") for m in methods}
    for sname, ids in subsets.items():
        arrays = {}
        for m in methods:
            d = by_m[m].loc[ids]
            I, U = d["intersection"].values, d["union"].values
            arrays[m] = (I, U)
            b = bootstrap_ci(I, U, n_boot=n_boot, ci=ci, seed=seed)
            res_rows.append(dict(
                method=m, subset=sname, n=len(ids), missing=int(d["missing"].sum()),
                gIoU=100 * giou(I, U), gIoU_lo=100 * b["giou_lo"], gIoU_hi=100 * b["giou_hi"],
                cIoU=100 * ciou(I, U), cIoU_lo=100 * b["ciou_lo"], cIoU_hi=100 * b["ciou_hi"]))
        for a, bm in valid_pairs:
            if a not in arrays or bm not in arrays:
                continue
            (Ia, Ua), (Ib, Ub) = arrays[a], arrays[bm]
            d = paired_bootstrap_diff(Ia, Ua, Ib, Ub, n_boot=n_boot, ci=ci, seed=seed)
            dg = 100 * (giou(Ia, Ua) - giou(Ib, Ub))
            dc = 100 * (ciou(Ia, Ua) - ciou(Ib, Ub))
            diff_rows.append(dict(
                pair=f"{a}-{bm}", subset=sname, n=len(ids),
                dgIoU=dg, dgIoU_lo=100 * d["dgiou_lo"], dgIoU_hi=100 * d["dgiou_hi"],
                dcIoU=dc, dcIoU_lo=100 * d["dciou_lo"], dcIoU_hi=100 * d["dciou_hi"],
                gIoU_sig=len(ids) >= MIN_N_FOR_SIG and not (d["dgiou_lo"] <= 0 <= d["dgiou_hi"]),
                cIoU_sig=len(ids) >= MIN_N_FOR_SIG and not (d["dciou_lo"] <= 0 <= d["dciou_hi"])))
    return pd.DataFrame(res_rows), pd.DataFrame(diff_rows)


def run_evaluation(cfg: dict, methods: list[str] | None = None,
                   make_plots: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ecfg = cfg["eval"]
    methods = methods or list(ecfg["methods"])
    present = [m for m in methods if mask_dir(cfg, m).is_dir()]
    for m in set(methods) - set(present):
        print(f"[warn] {mask_dir(cfg, m)} 가 없어 {m}는 평가에서 제외합니다")
    if not present:
        raise SystemExit("평가할 mask 폴더가 없습니다")
    metas = load_run_meta(cfg, present)
    for m, meta in metas.items():
        if meta.get("backend") == "mock":
            print(f"[warn] {m}: backend=mock 결과입니다 (테스트용)")
    check_rewrites_consistency(metas, cfg["paths"]["rewrites"])

    samples = list(dataset_from_config(cfg))
    labels_path = Path(cfg["paths"]["labels"])
    labels = pd.read_csv(labels_path, dtype={"image_id": str}, keep_default_na=False) if labels_path.exists() else None
    if labels is None:
        print(f"[info] {labels_path} 없음 → 유형별 집계 생략 (python -m eval.label_queries 로 생성)")

    per_image = compute_per_image(cfg, samples, present, ecfg.get("missing_pred", "empty"))
    subsets = subsets_of(per_image, labels)
    results, diffs = summarize(per_image, subsets, present, ecfg.get("pairs", []),
                               ecfg["n_bootstrap"], ecfg["ci"], ecfg["seed"])

    out = Path(cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(out / "per_image.csv", index=False)
    results.round(2).to_csv(out / "results.csv", index=False)
    diffs.round(2).to_csv(out / "diffs.csv", index=False)
    if make_plots:
        from eval.plots import plot_metric
        split = cfg["data"]["split"]
        plot_metric(results, "gIoU", out / "figures" / "giou_by_type.png", f"ReasonSeg {split} · gIoU by query type")
        plot_metric(results, "cIoU", out / "figures" / "ciou_by_type.png", f"ReasonSeg {split} · cIoU by query type")
    return per_image, results, diffs


def format_table(results: pd.DataFrame, diffs: pd.DataFrame) -> str:
    def ci(v, lo, hi):
        return f"{v:5.1f} [{lo:4.1f}, {hi:4.1f}]"
    lines = []
    r = results.copy()
    r["gIoU (95% CI)"] = [ci(a, b, c) for a, b, c in zip(r.gIoU, r.gIoU_lo, r.gIoU_hi)]
    r["cIoU (95% CI)"] = [ci(a, b, c) for a, b, c in zip(r.cIoU, r.cIoU_lo, r.cIoU_hi)]
    lines.append(r[["subset", "method", "n", "missing", "gIoU (95% CI)", "cIoU (95% CI)"]]
                 .to_string(index=False))
    if len(diffs):
        d = diffs.copy()
        d["ΔgIoU (95% CI)"] = [ci(a, b, c) + (" *" if s else "") for a, b, c, s in
                               zip(d.dgIoU, d.dgIoU_lo, d.dgIoU_hi, d.gIoU_sig)]
        d["ΔcIoU (95% CI)"] = [ci(a, b, c) + (" *" if s else "") for a, b, c, s in
                               zip(d.dcIoU, d.dcIoU_lo, d.dcIoU_hi, d.cIoU_sig)]
        lines.append(f"\npaired bootstrap 차이 (* = CI가 0을 포함하지 않음, n>={MIN_N_FOR_SIG}인 subset만 표시)")
        lines.append(d[["subset", "pair", "n", "ΔgIoU (95% CI)", "ΔcIoU (95% CI)"]].to_string(index=False))
    return "\n".join(lines)


def main():
    ap = base_arg_parser(__doc__)
    ap.add_argument("--method", action="append", default=None, help="평가할 방법 (기본: eval.methods)")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    cfg = config_from_args(args)
    _, results, diffs = run_evaluation(cfg, args.method, make_plots=not args.no_plots)
    print(format_table(results, diffs))
    print(f"\n저장: {cfg['paths']['results_dir']}")


if __name__ == "__main__":
    main()
