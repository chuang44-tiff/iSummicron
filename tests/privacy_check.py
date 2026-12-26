"""Basic privacy check for this source tree. Standard library only.

usage: python tests/privacy_check.py [ROOT]      (default: the repo this file is in)

Looks for personal folder paths, email addresses, keys and tokens, and files that should not be in
the tree (photos, video, raw files, unknown types, stray binary files). A finding names the check and
file:line and never prints the matched text, because CI logs can be public. String fields inside
.npz files are scanned too. File metadata and zip structure are not checked here.

In a git work tree the tracked files are checked, otherwise every file under ROOT.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".txt", ".json"}
TEXT_NAMES = {"LICENSE", "NOTICE", ".gitignore"}
WEB_DIR = "summicron/gui/web/"
WEB_SUFFIXES = {".html", ".js", ".css", ".svg"}
# suffix: (the only folder it may be in, the bytes the file must start with)
BINARY = {
    ".npz": ("summicron/_artifacts/", b"PK\x03\x04"),
    ".woff2": ("summicron/gui/web/fonts/", b"wOF2"),
}
MEDIA_SUFFIXES = {
    "." + s for s in
    "heic heif hif jpg jpeg png gif tif tiff bmp webp avif dng cr2 cr3 nef arw raf rw2 orf raw "
    "mov mp4 m4v avi mkv".split()
}

# A home folder with a user name, or a mounted volume. The look-behind leaves web addresses alone.
PATH_RE = re.compile(r"(?<![A-Za-z0-9._-])/(?:Users|home|Volumes)/[A-Za-z0-9_]", re.IGNORECASE)
EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+)@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9-])")
SECRET_RES = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY[A-Z ]*-----"),
    re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    re.compile(r"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![0-9A-Za-z])"),
)


def _email_allowed(local: str, domain: str) -> bool:
    local, domain = local.lower(), domain.lower()
    if local == "noreply" or domain == "users.noreply.github.com":
        return True
    if domain.endswith((".invalid", ".test")):
        return True
    return any(domain == d or domain.endswith("." + d) for d in ("example.com", "example.org", "example.net"))


def scan_text(text: str) -> list[tuple[str, int]]:
    """(check, line number) for every hit in TEXT."""
    hits = [("personal-path", m.start()) for m in PATH_RE.finditer(text)]
    hits += [("email", m.start()) for m in EMAIL_RE.finditer(text) if not _email_allowed(*m.groups())]
    hits += [("secret", m.start()) for r in SECRET_RES for m in r.finditer(text)]
    return sorted({(check, text.count("\n", 0, pos) + 1) for check, pos in hits})


def npz_strings(path: Path):
    """The text of every string array in an .npz file."""
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            header, _, body = z.read(name).partition(b"\n")
            if b"'<U" in header:
                yield body.decode("utf-32-le", errors="replace")
            elif b"'|S" in header:
                yield body.decode("latin-1")


def check_file(root: Path, rel: str) -> list[str]:
    path = root / rel
    suffix = path.suffix.lower()
    if path.is_symlink() or not path.is_file():
        return [f"not-a-regular-file {rel}"]
    if suffix in MEDIA_SUFFIXES:
        return [f"media-file {rel}"]
    try:
        if suffix in BINARY:
            folder, magic = BINARY[suffix]
            if not rel.startswith(folder):
                return [f"binary-place {rel}"]
            with path.open("rb") as f:
                if f.read(len(magic)) != magic:
                    return [f"binary-content {rel}"]
            strings = npz_strings(path) if suffix == ".npz" else ()
            return sorted({f"{check} {rel}" for s in strings for check, _ in scan_text(s)})
        web = suffix in WEB_SUFFIXES and rel.startswith(WEB_DIR)
        if not (web or suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES):
            return [f"file-type {rel}"]
        data = path.read_bytes()
        if b"\0" in data:
            return [f"binary-content {rel}"]
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [f"not-utf8 {rel}"]
    except (OSError, zipfile.BadZipFile):
        return [f"unreadable {rel}"]
    return [f"{check} {rel}:{line}" for check, line in scan_text(text)]


def list_files(root: Path) -> list[str]:
    if (root / ".git").exists():
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
        return [os.fsdecode(p) for p in out.split(b"\0") if p]
    found = []
    for folder, dirs, files in os.walk(root):
        links = [d for d in dirs if os.path.islink(os.path.join(folder, d))]
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        found += [Path(folder, n).relative_to(root).as_posix() for n in files + links if n not in SKIP_DIRS]
    return sorted(found)


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parents[1]
    try:
        files = list_files(root)
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        print("privacy check FAIL: no files found")
        return 1
    findings = [line for rel in files for line in check_file(root, rel)]
    for line in findings:
        print(line)
    if findings:
        print(f"privacy check FAIL: {len(findings)} finding(s) in {len(files)} files")
        return 1
    print(f"privacy check PASS: {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
