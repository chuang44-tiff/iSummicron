"""No image files are tracked under the GUI package, its scripts or the tests."""
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXT = (".png", ".jpg", ".jpeg", ".heic", ".webp", ".tif", ".tiff", ".gif")


def test_no_images_tracked():
    try:
        out = subprocess.check_output(["git", "ls-files", "summicron/gui", "scripts/s36", "tests"], cwd=REPO,
                                      text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    bad = [p for p in out.splitlines() if p.lower().endswith(EXT)]
    assert not bad, bad
