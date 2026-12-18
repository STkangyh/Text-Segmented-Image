import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "reproduce_eval.py"


def test_reproduce_eval_smoke(tmp_path):
    data_dir = tmp_path / "toy"
    out_dir = tmp_path / "out"
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--smoke",
            "--skip-pytest",
            "--no-plots",
            "--data-root",
            str(data_dir),
            "--output-root",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    res_dir = out_dir / "val" / "results"
    assert (res_dir / "results.csv").is_file()
    assert (res_dir / "diffs.csv").is_file()


def test_reproduce_eval_missing_files_clean_message(tmp_path):
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--split",
            "test",
            "--data-root",
            str(tmp_path / "empty_data"),
            "--output-root",
            str(tmp_path / "empty_out"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "Traceback" not in res.stderr
    combined = res.stdout + res.stderr
    assert "필요한 파일이 없습니다" in combined
    assert "Google Drive" in combined
