import zipfile

from data.prepare_reasonseg import prepare
from data.reasonseg import ReasonSegDataset


def _zip_toy(toy_root, zpath, inner_prefix):
    with zipfile.ZipFile(zpath, "w") as zf:
        for p in (toy_root / "val").iterdir():
            zf.write(p, f"{inner_prefix}{p.name}")
        zf.writestr("__MACOSX/._junk", "x")


def test_prepare_handles_nested_folders(toy_root, tmp_path):
    z = tmp_path / "val.zip"
    _zip_toy(toy_root, z, "ReasonSeg/val/")          # zip 안에 폴더가 두 단계
    out = tmp_path / "ReasonSeg"
    assert prepare(z, out) == 6
    assert len(ReasonSegDataset(out, "val")) == 6
    assert prepare(z, out) == 6                      # 이미 있으면 skip


def test_prepare_flat_zip(toy_root, tmp_path):
    z = tmp_path / "test.zip"
    _zip_toy(toy_root, z, "")                        # zip 바로 아래에 파일
    out = tmp_path / "RS"
    assert prepare(z, out) == 6
    assert (out / "test").is_dir()
