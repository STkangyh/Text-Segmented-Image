import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def toy_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("toy")
    subprocess.run([sys.executable, "-m", "data.make_toy_dataset", "--out", str(root), "--n", "6"],
                   cwd=REPO, check=True, capture_output=True)
    return root


def run_module(module: str, *args: str) -> subprocess.CompletedProcess:
    """entry point를 실제 명령처럼 실행 (python -m ...)."""
    proc = subprocess.run([sys.executable, "-m", module, *args], cwd=REPO,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(f"{module} failed\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc
