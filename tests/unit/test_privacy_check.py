"""tests/privacy_check.py on small made-up trees. Trigger strings are built from pieces on purpose."""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "privacy_check.py"

AT = "@"
SL = "/"
NPZ_DIR = "summicron/_artifacts/"
FONT_DIR = "summicron/gui/web/fonts/"
WEB_DIR = "summicron/gui/web/"


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True, timeout=120)


def tree(tmp_path: Path, files: dict) -> Path:
    for rel, data in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return tmp_path


def npz(note: str) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, kernels=np.zeros(4, np.float32), note=np.array(note))
    return buf.getvalue()


def address(local: str, domain: str) -> str:
    return local + AT + domain


BAD_TEXT = {
    "mac-home": ("personal-path", SL + "Users" + SL + "someone/x.py"),
    "linux-home": ("personal-path", SL + "home" + SL + "someone/x.py"),
    "volume": ("personal-path", SL + "Volumes" + SL + "Disk/x.py"),
    "file-url": ("personal-path", "file:" + SL * 2 + SL + "Users" + SL + "someone"),
    "email": ("email", address("someone", "corp-mail.org")),
    "private-key": ("secret", "-" * 5 + "BEGIN RSA PRIVATE " + "KEY" + "-" * 5),
    "github": ("secret", "gh" + "p_" + "a1" * 18),
    "github-fine": ("secret", "github" + "_pat_" + "a1" * 20),
    "anthropic": ("secret", "sk-" + "ant-" + "api03-" + "a1" * 20),
    "aws": ("secret", "AK" + "IA" + "ABCD1234" * 2),
}

GOOD_TEXT = [
    "see the home folder, ~/photos, $HOME/x and /tmp/x",
    "https:" + SL * 2 + "site.invalid" + SL + "home" + SL + "page",
    "the " + SL + "home" + SL + " and " + SL + "Users" + SL + " prefixes on their own",
    address("12+someone", "users.noreply.github.com"),
    address("noreply", "anthropic.com"),
    " ".join(address("a", d) for d in ("example.com", "example.org", "mail.example.net", "x.invalid", "y.test")),
    "git+https:" + SL * 2 + "host.invalid/o/r.git" + AT + "v0.6.1",
    "pkg " + AT + " https:" + SL * 2 + "host.invalid/pkg.whl",
    AT + "pytest.mark.slow\ndef f(): pass",
    "gh" + "p_short, sk-" + "ant-..., AK" + "IA only",
]


@pytest.mark.parametrize("name", sorted(BAD_TEXT))
def test_text_rule_fails_and_never_echoes(tmp_path, name):
    check, bad = BAD_TEXT[name]
    r = run(tree(tmp_path, {"a.py": f"x = 1\n# {bad}\n"}))
    assert r.returncode == 1
    assert f"{check} a.py:2" in r.stdout.splitlines()
    assert bad not in r.stdout + r.stderr
    assert "someone" not in r.stdout + r.stderr


def test_clean_tree_passes_with_a_file_count(tmp_path):
    files = {f"a{i}.py": text for i, text in enumerate(GOOD_TEXT)}
    files.update({
        "LICENSE": "x", "NOTICE": "x", ".gitignore": "x", "docs/a.md": "é", "a.toml": "", "a.yml": "",
        "a.txt": "", "a.json": "{}", WEB_DIR + "a.html": "", WEB_DIR + "a.js": "", WEB_DIR + "a.css": "",
        WEB_DIR + "a.svg": "<svg/>", FONT_DIR + "a.woff2": b"wOF2\0\xff", NPZ_DIR + "a.npz": npz("plain note"),
    })
    r = run(tree(tmp_path, files))
    assert (r.returncode, r.stdout) == (0, f"privacy check PASS: {len(files)} files\n"), r.stdout


@pytest.mark.parametrize("rel,data,check", [
    ("a.heic", b"x", "media-file"),
    ("a.JPG", b"x", "media-file"),
    ("sub/a.Png", b"x", "media-file"),
    ("a.dng", b"x", "media-file"),
    (WEB_DIR + "a.mp4", b"x", "media-file"),
    ("a.pdf", b"x", "file-type"),
    ("Makefile", b"x", "file-type"),
    ("a.svg", b"<svg/>", "file-type"),
    ("a.js", b"", "file-type"),
    ("a.npz", b"PK\x03\x04", "binary-place"),
    ("a.woff2", b"wOF2", "binary-place"),
    (FONT_DIR + "a.woff2", b"\xff\xd8\xff", "binary-content"),
    (NPZ_DIR + "a.npz", b"\xff\xd8\xff", "binary-content"),
    (NPZ_DIR + "a.npz", b"PK\x03\x04broken", "unreadable"),
    ("a.py", b"x\0y", "binary-content"),
    ("a.md", b"caf\xe9", "not-utf8"),
])
def test_file_rules(tmp_path, rel, data, check):
    r = run(tree(tmp_path, {rel: data}))
    assert r.returncode == 1
    assert f"{check} {rel}" in r.stdout.splitlines(), r.stdout


def test_npz_string_fields_are_scanned(tmp_path):
    bad = address("someone", "corp-mail.org")
    r = run(tree(tmp_path, {NPZ_DIR + "a.npz": npz("by " + bad)}))
    assert r.returncode == 1 and f"email {NPZ_DIR}a.npz" in r.stdout.splitlines(), r.stdout
    assert bad not in r.stdout
    with zipfile.ZipFile(tmp_path / NPZ_DIR / "a.npz") as z:
        assert "note.npy" in z.namelist()


def test_symlink_fails(tmp_path):
    tree(tmp_path, {"a.py": ""})
    (tmp_path / "b.py").symlink_to("a.py")
    r = run(tmp_path)
    assert r.returncode == 1 and "not-a-regular-file b.py" in r.stdout


def test_no_files_fails_closed(tmp_path):
    for root in (tmp_path, tmp_path / "missing"):
        r = run(root)
        assert r.returncode == 1 and "no files found" in r.stdout


def test_walk_ignores_caches(tmp_path):
    tree(tmp_path, {"a.py": "", "__pycache__/a.pyc": b"\0", ".pytest_cache/x": b"\0", ".ruff_cache/x": b"\0",
                    "p.egg-info/PKG-INFO": "", ".git": "gitdir: nowhere"})
    (tmp_path / ".git").unlink()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / ".git").mkdir()
    (tmp_path / "sub" / ".git" / "x").write_bytes(b"\0")
    r = run(tmp_path)
    assert (r.returncode, r.stdout) == (0, "privacy check PASS: 1 files\n"), r.stdout


def test_git_work_tree_checks_tracked_files_only(tmp_path):
    tree(tmp_path, {"a.py": "", "untracked.png": b"x"})
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.py"], check=True)
    r = run(tmp_path)
    assert (r.returncode, r.stdout) == (0, "privacy check PASS: 1 files\n"), r.stdout


def test_check_and_this_test_do_not_trip_the_check(tmp_path):
    (tmp_path / "tests" / "unit").mkdir(parents=True)
    shutil.copy(SCRIPT, tmp_path / "tests" / "privacy_check.py")
    shutil.copy(__file__, tmp_path / "tests" / "unit" / "test_privacy_check.py")
    r = run(tmp_path)
    assert r.returncode == 0, r.stdout


@pytest.mark.skipif((ROOT / "release" / "public-overlay").is_dir(), reason="dev tree: not meant to pass")
@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="not a git checkout: test leftovers would be scanned")
def test_this_tree_passes():
    r = run(ROOT)
    assert r.returncode == 0, r.stdout
