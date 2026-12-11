"""The lab pipeline (load -> resample -> features -> metrics -> stability -> campaign)
ships its own gate selftests on synthetic data; run them under pytest."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("numpy")

LAB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lab")


@pytest.mark.parametrize("module", ["load", "resample", "features", "metrics", "stability", "campaign"])
def test_lab_gate(module, tmp_path):
    env = dict(os.environ, CSI_CACHE_DIR=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, f"{module}.py", "--selftest"], cwd=LAB, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_viewer_selftest():
    root = os.path.dirname(LAB)
    r = subprocess.run([sys.executable, "viewer.py", "--selftest"], cwd=root,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout[-2000:]
