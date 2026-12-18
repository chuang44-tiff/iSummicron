"""App identity: names, directories, temp prefix and export file name (placeholders until U10)."""
from __future__ import annotations

import re
from pathlib import Path

APP_NAME = "Bokeh Lab"
# Placeholder until the repository owner and the bundle id are ruled (U10).
BUNDLE_ID = "io.github.repo-owner.bokehlab"
TEMP_PREFIX = "bokehlab-"
EXPORT_SUFFIX = ".jpg"


def support_dir() -> Path:
    """Application Support folder (not created here)."""
    return Path.home() / "Library" / "Application Support" / APP_NAME


def cache_dir() -> Path:
    """Caches folder (not created here)."""
    return Path.home() / "Library" / "Caches" / BUNDLE_ID


def f_number_text(f_number: float) -> str:
    """'2' for 2.0, '1.4' for 1.4 (one decimal otherwise)."""
    r = round(float(f_number), 1)
    return str(int(r)) if r == int(r) else f"{r:.1f}"


def export_name(source_name: str, focal_mm: float, f_number: float, tag: str = "") -> str:
    """``<stem>-<focal>mm-f<N>[-<tag>].jpg`` from the basename of the photo the user chose.

    ``tag`` is the lens entry's own (``lenses.with_tags``): empty unless it is needed to keep another lens's name apart.
    """
    stem = Path(str(source_name)).stem or "photo"
    stem = re.sub(r"[^\w.\- ]+", "_", stem).strip(" .") or "photo"
    tail = f"-{tag}" if tag else ""
    return f"{stem}-{int(round(focal_mm))}mm-f{f_number_text(f_number)}{tail}{EXPORT_SUFFIX}"
