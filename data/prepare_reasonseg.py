"""ReasonSeg zip(val.zip, test.zip, train.zip) → {out}/{split}/*.jpg + *.json 으로 풀기.

배포처: LISA README의 Google Drive 폴더
  https://drive.google.com/drive/folders/125mewyg5Ao6tZ3ZdJ-1-E3n04LGVELqy
  (val.zip 264MB, test.zip 1.12GB, train.zip 500MB)

python -m data.prepare_reasonseg --zips /path/val.zip /path/test.zip --out datasets/ReasonSeg

zip 안의 폴더 깊이가 어떻든, 이미지+json 짝이 가장 많이 든 폴더를 찾아 {out}/{split}/ 로 옮긴다.
split 이름은 zip 파일 이름(val.zip → val)에서 가져온다. 이미 풀려 있으면 건너뛴다.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def count_pairs(d: Path) -> int:
    return sum(1 for p in d.iterdir()
               if p.suffix.lower() in IMAGE_EXTS and p.with_suffix(".json").exists())


def find_pair_dir(root: Path) -> Path | None:
    best, best_n = None, 0
    for d in [root, *[p for p in root.rglob("*") if p.is_dir()]]:
        if "__MACOSX" in d.parts:
            continue
        n = count_pairs(d)
        if n > best_n:
            best, best_n = d, n
    return best


def prepare(zip_path: Path, out_root: Path, split: str | None = None, force: bool = False) -> int:
    split = split or zip_path.stem.lower()
    dest = out_root / split
    if dest.is_dir() and count_pairs(dest) > 0 and not force:
        n = count_pairs(dest)
        print(f"[skip] {dest} 에 이미 {n}쌍이 있습니다 (--force 로 다시 풀기)")
        return n
    out_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_root) as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():   # zip 밖으로 나가는 경로(../) 방지
                target = (tmp / name).resolve()
                if not str(target).startswith(str(tmp.resolve())):
                    raise ValueError(f"zip 안에 잘못된 경로가 있습니다: {name}")
            zf.extractall(tmp)
        src = find_pair_dir(tmp)
        if src is None:
            raise SystemExit(f"{zip_path}: 이미지+json 짝을 찾지 못했습니다")
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(src), str(dest))
    n = count_pairs(dest)
    print(f"{zip_path.name} → {dest}  ({n}쌍)")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--out", default="datasets/ReasonSeg")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    expected = {"train": 239, "val": 200, "test": 779}
    for z in args.zips:
        z = Path(z)
        n = prepare(z, Path(args.out), force=args.force)
        exp = expected.get(z.stem.lower())
        if exp and n != exp:
            print(f"[warn] {z.stem}: {n}쌍 (README 기준 {exp}장). 압축이 덜 받아졌는지 확인하세요.")


if __name__ == "__main__":
    main()
