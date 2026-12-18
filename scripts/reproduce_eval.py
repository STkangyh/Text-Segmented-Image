"""채점자용 원클릭 재현·검증 스크립트 (GPU 불필요, macOS · Linux · Windows 공통).

사용 예:
  1) 데이터·GPU 없이 코드/파이프라인 정상 작동 확인:
     python scripts/reproduce_eval.py --smoke

  2) 제출 산출물로 보고서 test 표·진단 수치 재현:
     python scripts/reproduce_eval.py --split test

  3) val + test 모두 재현 (datasets/ReasonSeg/val 과 outputs/val 배치 시):
     python scripts/reproduce_eval.py --split all
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def _run_module(module: str, args: list[str], allow_nonzero: bool = False) -> int:
    cmd = [sys.executable, "-m", module, *args]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    if res.returncode != 0 and not allow_nonzero:
        raise SystemExit(res.returncode)
    return res.returncode


def run_smoke(args: argparse.Namespace) -> None:
    """GPU 및 원본 ReasonSeg 데이터 없이 pytest + toy/mock 전체 파이프라인을 검증한다."""
    if not args.skip_pytest:
        _run_module("pytest", ["-q"])

    data_root = args.data_root or "datasets/toy"
    output_root = args.output_root or "outputs_smoke"
    split = "val"
    n = 5

    _run_module("data.make_toy_dataset", ["--out", data_root, "--n", str(n)])
    common = [
        "--split", split,
        "--limit", str(n),
        "--output-root", output_root,
        "--set", f"paths.data_root={data_root}",
    ]
    _run_module("rewrite.run", [*common, "--set", "rewrite.backend=mock", "--overwrite"])
    _run_module("sam3_seg.run", ["--method", "A", *common, "--set", "sam3.backend=mock", "--overwrite", "--force"])
    _run_module("sam3_seg.run", ["--method", "B", *common, "--set", "sam3.backend=mock", "--overwrite", "--force"])
    _run_module("diffusion.run", [*common, "--set", "diffusion.backend=mock", "--overwrite", "--force"])
    _run_module("eval.label_queries", common)
    if _run_module("eval.check_masks", common, allow_nonzero=True) != 0:
        print("[smoke] (mock 결과라 check_masks 경고가 나오는 것이 정상)")
    eval_args = [*common]
    if args.no_plots:
        eval_args.append("--no-plots")
    _run_module("eval.evaluate", eval_args)

    res_dir = _resolve(output_root) / split / "results"
    print(f"\n[OK] smoke 검증 완료 (toy/mock 결과: {res_dir})")


def _check_split_inputs(
    split: str,
    data_root: Path,
    output_root: Path,
    force_rethreshold: bool,
) -> tuple[bool, bool]:
    """필수 파일 존재 여부를 점검한다. (need_rethreshold, has_heatmap) 반환."""
    missing: list[str] = []
    split_data = data_root / split
    split_out = output_root / split

    if not split_data.is_dir():
        missing.append(f"원본 데이터 폴더: {split_data} (LISA val.zip / test.zip을 data.prepare_reasonseg로 해제)")
    if not (split_out / "labels.csv").is_file():
        missing.append(f"유형 라벨 파일: {split_out / 'labels.csv'}")
    if not (split_out / "rewrites.json").is_file():
        missing.append(f"MLLM 출력 파일: {split_out / 'rewrites.json'}")

    for m in ("A", "B"):
        mdir = split_out / "masks" / m
        if not mdir.is_dir():
            missing.append(f"예측 마스크 폴더({m}): {mdir}")

    c_val_dir = split_out / "masks" / "C_val"
    heatmap_dir = split_out / "heatmaps" / "C"
    thresh_json = output_root / "val" / "results" / "c_threshold.json"
    has_heatmap = heatmap_dir.is_dir() and any(heatmap_dir.glob("*.png"))
    need_rethreshold = False

    if force_rethreshold:
        need_rethreshold = True
        if not has_heatmap:
            missing.append(f"heatmap 폴더(--rethreshold 필요): {heatmap_dir}")
        if not thresh_json.is_file():
            missing.append(f"val threshold 파일: {thresh_json}")
    elif not c_val_dir.is_dir():
        if has_heatmap and thresh_json.is_file():
            need_rethreshold = True
        else:
            missing.append(
                f"C_val 마스크 폴더({c_val_dir}) 또는 재생성용 heatmap({heatmap_dir}) + {thresh_json}"
            )

    if missing:
        print(f"[오류] '{split}' split 채점 재현에 필요한 파일이 없습니다:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        print(
            "\n제출 패키지 또는 함께 제공된 Google Drive 링크에서 산출물을 받아 "
            f"'{output_root}/{split}/' 및 '{data_root}/{split}/' 경로에 배치한 뒤 다시 실행하세요.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    return need_rethreshold, has_heatmap


def run_split(split: str, args: argparse.Namespace) -> None:
    data_root_str = args.data_root or "datasets/ReasonSeg"
    output_root_str = args.output_root or "outputs"
    data_root = _resolve(data_root_str)
    output_root = _resolve(output_root_str)

    need_rethreshold, has_heatmap = _check_split_inputs(
        split, data_root, output_root, force_rethreshold=args.rethreshold
    )

    base = [
        "--split", split,
        "--output-root", output_root_str,
        "--set", f"paths.data_root={data_root_str}",
    ]

    if need_rethreshold:
        re_args = [*base, "--from-val"]
        if args.rethreshold:
            re_args.extend(["--overwrite", "--force"])
        _run_module("diffusion.rethreshold", re_args)

    split_out = output_root / split
    check_methods = [m for m in ("A", "B", "C", "C_val") if (split_out / "masks" / m).is_dir()]
    check_args = [*base]
    for m in check_methods:
        check_args.extend(["--method", m])
    _run_module("eval.check_masks", check_args)

    eval_args = [
        *base,
        "--method", "A",
        "--method", "B",
        "--method", "C_val",
        "--set", "eval.pairs=[[B,A],[C_val,B],[C_val,A]]",
    ]
    if args.no_plots:
        eval_args.append("--no-plots")
    _run_module("eval.evaluate", eval_args)

    _run_module("eval.subset_diff", base)

    if has_heatmap and not args.no_oracle:
        _run_module("diffusion.oracle_threshold", base)

    res_dir = split_out / "results"
    print(f"\n[OK] '{split}' split 재현 완료. 생성된 결과 파일:")
    for fn in (
        "results.csv",
        "diffs.csv",
        "subset_diffs.csv",
        "type_by_length.csv",
        "per_image.csv",
        "c_oracle_summary.json",
    ):
        p = res_dir / fn
        if p.is_file():
            print(f"  - {p}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="채점자용 원클릭 재현·검증 스크립트 (GPU 불필요, OS 무관)"
    )
    ap.add_argument("--smoke", action="store_true",
                    help="데이터·GPU 없이 pytest + toy/mock 전체 파이프라인 검증")
    ap.add_argument("--skip-pytest", action="store_true",
                    help="--smoke 실행 시 pytest 단계 건너뛰기")
    ap.add_argument("--split", choices=["val", "test", "all"], default=None,
                    help="제출 산출물로 보고서 수치 재현 (val | test | all)")
    ap.add_argument("--data-root", default=None,
                    help="데이터셋 루트 (기본: --smoke는 datasets/toy, 그 외 datasets/ReasonSeg)")
    ap.add_argument("--output-root", default=None,
                    help="출력 루트 (기본: --smoke는 outputs_smoke, 그 외 outputs)")
    ap.add_argument("--rethreshold", action="store_true",
                    help="heatmaps/C 와 val c_threshold.json 으로부터 C_val mask 강제 재생성")
    ap.add_argument("--no-oracle", action="store_true",
                    help="diffusion.oracle_threshold 실행 생략")
    ap.add_argument("--no-plots", action="store_true",
                    help="eval.evaluate 그래프 저장 생략")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if not args.smoke and args.split is None:
        ap.print_help()
        raise SystemExit(2)

    if args.smoke:
        run_smoke(args)
    if args.split is not None:
        splits = ["val", "test"] if args.split == "all" else [args.split]
        for sp in splits:
            run_split(sp, args)


if __name__ == "__main__":
    main()
