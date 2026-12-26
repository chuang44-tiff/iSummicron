"""Dev-only checks for stage_app.sh: the Mac app dmg and sources zip of 0.6.1 and later.

The files are small stand-ins and `hdiutil` is a stub on PATH (it logs its calls and "mounts" a folder that
holds an app with the version in FAKE_APP_VERSION). `unzip` and `plutil` are the real ones.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
if not (REL / "stage_app.sh").is_file():
    pytest.skip("scripts/release is not present (public tree)", allow_module_level=True)
if sys.platform != "darwin":
    pytest.skip("needs macOS (plutil)", allow_module_level=True)

V = "0.6.1"
DMG, ZIP = f"BokehLab-{V}-arm64.dmg", f"BokehLab-{V}-sources.zip"

STUB = r"""#!/bin/bash
echo "$*" >> "$HDI_LOG"
cmd="$1"; shift
case "$cmd" in
  verify) exit "${FAKE_VERIFY_RC:-0}" ;;
  attach)
    while [ $# -gt 1 ]; do [ "$1" != -mountpoint ] || mnt="$2"; shift; done
    mkdir -p "$mnt/Bokeh Lab.app/Contents"
    printf '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleShortVersionString</key><string>%s</string></dict></plist>' \
      "${FAKE_APP_VERSION}" > "$mnt/Bokeh Lab.app/Contents/Info.plist" ;;
  detach) for d; do mnt="$d"; done; rm -rf "${mnt:?}/Bokeh Lab.app" ;;
esac
"""


class Stage:
    def __init__(self, tmp: Path):
        self.src, self.out, self.log = tmp / "dist", tmp / "assets", tmp / "hdiutil.log"
        self.src.mkdir()
        bin_ = tmp / "bin"
        bin_.mkdir()
        (bin_ / "hdiutil").write_text(STUB)
        (bin_ / "hdiutil").chmod(0o755)
        self.env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", PUBLISH_PY=sys.executable,
                        HDI_LOG=str(self.log), FAKE_APP_VERSION=V)
        (self.src / DMG).write_bytes(b"stand-in dmg")
        with zipfile.ZipFile(self.src / ZIP, "w") as z:
            z.writestr("a.txt", "stand-in sources")

    def sh(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(REL / "stage_app.sh"), *map(str, args)], env=self.env,
                              capture_output=True, text=True)

    def stage(self, dmg: Path | None = None, zip_: Path | None = None) -> subprocess.CompletedProcess:
        return self.sh(V, dmg or self.src / DMG, zip_ or self.src / ZIP, self.out)

    def calls(self) -> list[str]:
        return [ln.split()[0] for ln in self.log.read_text().splitlines()] if self.log.exists() else []


@pytest.fixture()
def s(tmp_path):
    return Stage(tmp_path)


def _nothing_staged(s):
    assert not s.out.exists() or not list(s.out.iterdir()), list(s.out.iterdir())


def test_stage_then_verify(s):
    r = s.stage()
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in s.out.iterdir()) == ["APP.txt", DMG, ZIP]
    for n in (DMG, ZIP):
        assert f"{hashlib.sha256((s.out / n).read_bytes()).hexdigest()}  {n}" in (s.out / "APP.txt").read_text()
    assert s.calls() == ["verify", "attach", "detach"]
    attach = s.log.read_text().splitlines()[1]
    assert "-readonly" in attach and "-nobrowse" in attach
    r = s.sh("--verify", V, s.out)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("name", [DMG, ZIP])
def test_missing_or_empty_input_is_refused(s, name):
    (s.src / name).write_bytes(b"")
    r = s.stage()
    assert r.returncode == 4 and "is empty" in r.stderr, r.stderr
    (s.src / name).unlink()
    r = s.stage()
    assert r.returncode == 4 and "missing file" in r.stderr, r.stderr
    _nothing_staged(s)


@pytest.mark.parametrize(("good", "bad"), [(DMG, "BokehLab-0.6.0-arm64.dmg"), (DMG, "BokehLab-0.6.1-trial4-arm64.dmg"),
                                           (ZIP, "BokehLab-0.6.0-sources.zip"), (ZIP, "sources.zip")])
def test_misnamed_input_is_refused(s, good, bad):
    (s.src / good).rename(s.src / bad)
    r = s.stage(**{"dmg" if good == DMG else "zip_": s.src / bad})
    assert r.returncode == 4 and "is not named" in r.stderr, r.stderr
    _nothing_staged(s)


def test_wrong_app_version_is_refused_and_detached(s):
    s.env["FAKE_APP_VERSION"] = "0.6.1-trial4"
    r = s.stage()
    assert r.returncode == 4 and "0.6.1-trial4" in r.stderr, r.stderr
    assert s.calls()[-1] == "detach"
    _nothing_staged(s)


def test_failed_hdiutil_verify_is_refused_before_mounting(s):
    s.env["FAKE_VERIFY_RC"] = "1"
    r = s.stage()
    assert r.returncode == 4 and "hdiutil verify" in r.stderr, r.stderr
    assert s.calls() == ["verify"]
    _nothing_staged(s)


def test_broken_zip_is_refused_and_drops_an_earlier_pass(s):
    assert s.stage().returncode == 0
    (s.src / ZIP).write_bytes(b"not a zip")
    r = s.stage()
    assert r.returncode == 4 and "unzip -t" in r.stderr, r.stderr
    assert not (s.out / "APP.txt").exists() and s.sh("--verify", V, s.out).returncode == 4


@pytest.mark.parametrize("name", [DMG, ZIP, "APP.txt"])
def test_verify_refuses_a_missing_file(s, name):
    assert s.stage().returncode == 0
    (s.out / name).unlink()
    r = s.sh("--verify", V, s.out)
    assert r.returncode == 4 and name in r.stderr, r.stderr


@pytest.mark.parametrize("name", [DMG, ZIP])
def test_verify_refuses_a_changed_file(s, name):
    assert s.stage().returncode == 0
    with open(s.out / name, "ab") as f:
        f.write(b"x")
    r = s.sh("--verify", V, s.out)
    assert r.returncode == 4 and "changed after staging" in r.stderr, r.stderr


def test_versions_before_061_have_no_app_files(s):
    r = s.sh("0.6.0", s.src / DMG, s.src / ZIP, s.out)
    assert r.returncode == 2 and "0.6.1 and later" in r.stderr, r.stderr
    _nothing_staged(s)
