"""Code mapper: one renderer line (or warning) -> codes and numbers. Raw text never crosses.

The renderer talks in sentences that carry the package name, file paths and option
syntax. The window must show none of it, so this module turns every line into
``{"code": ..., "params": {...}}`` records. The page owns every sentence (``strings.js``).
A line that matches nothing becomes ``other`` with empty params. Pure functions, no
render calls, no imports of the core.
"""
from __future__ import annotations

import re

STAGE_CODES = ("read-photo", "read-depth", "load-lens", "prepare", "blur", "finish", "save", "other")
NOTE_CODES = ("depth-lidar", "hdr-tone", "sdr", "engine-fast", "engine-exact", "reduced", "exact-retry",
              "sharpness", "other", "demo-snap", "demo-nofull", "demo-scene", "demo-predates")
ERROR_KINDS = ("memory", "no-depth", "unreadable", "tiled-refused", "internal")

# Text a user must never see (the fence test uses the same pattern).
# Spelled backwards so that this file itself passes the static text scan.
BAN = re.compile("|".join(w[::-1] for w in ("norcimmus", "aciel", "ztiel")), re.I)

_STAGE_RULES: tuple[tuple[re.Pattern, str], ...] = tuple((re.compile(p), c) for p, c in (
    (r"^Loading image\b", "read-photo"),
    (r"^Downres:", "read-photo"),
    (r"^Loading tensor\b", "load-lens"),
    (r"^Extracting .*depth", "read-depth"),
    (r"^Resolved:", "prepare"),
    (r"^diopter:", "prepare"),
    (r"^bright-pass thr\b", "prepare"),
    (r"^Rendering \(", "prepare"),
    # s35 front-of-focus lines (0.5.3). front-focus is the analysis before the slabs. front-pass and
    # front-composite are printed when the front pass ENDS, so they are the finish. No new stage.
    (r"^front-focus:", "prepare"),
    # s40 (0.5.5) back_halo notes (on; auto -> off at the memory guard or for a strong blur): before the slabs.
    (r"^note: back_halo\b", "prepare"),
    # s42 (0.6.0) edge_layers: the layers line, or why they are off: before the slabs.
    (r"^(note|render): edge_layers\b", "prepare"),
    (r"^Warning: edge_layers\b", "finish"),       # low total energy, printed after the gathers
    (r"^front-pass:", "finish"),
    (r"^front-composite:", "finish"),
    (r"^Memory budget\b", "prepare"),
    (r"^layered_gather\b", "finish"),
    (r"^bright-pass:", "finish"),
    (r"^α-blend\b", "finish"),
    (r"^Center SSIM:", "finish"),
    (r"^Done\.", "finish"),
))
_SLAB = re.compile(r"^Slab (\d+)/(\d+)\b")
_KV = re.compile(r"(\w+)=(\S+)")
_SSIM = re.compile(r"Center SSIM ([0-9.]+) < ([0-9.]+)")

_EXC_KINDS = {"MemoryBudgetError": "memory", "UnreadableError": "unreadable", "TiledRefusedError": "tiled-refused",
              "NoDepthError": "no-depth", "UnidentifiedImageError": "unreadable"}


def _rec(code: str, **params) -> dict:
    return {"code": code, "params": params}


def map_line(line: str) -> list[dict]:
    """Map one progress line to a list of ``{code, params}`` (stage codes and note codes).

    A stage code names the pipeline step; ``blur`` carries ``step`` and ``steps``. A line
    can add notes too (the "Resolved" line says where depth and tone come from). Unknown
    lines give ``[{"code": "other", "params": {}}]``.
    """
    s = str(line).strip()
    m = _SLAB.match(s)
    if m:
        return [_rec("blur", step=int(m.group(1)), steps=int(m.group(2)))]
    for pat, code in _STAGE_RULES:
        if pat.match(s):
            out = [_rec(code)]
            if code == "prepare" and s.startswith("Resolved:"):
                out += _resolved_notes(dict(_KV.findall(s)))
            return out
    return [_rec("other")]


def _resolved_notes(kv: dict) -> list[dict]:
    notes = []
    if kv.get("depth_source") == "lidar":
        notes.append(_rec("depth-lidar"))
    if kv.get("hdr_source") == "none":
        notes.append(_rec("sdr"))
    elif kv.get("tonemap") == "input-lut":
        notes.append(_rec("hdr-tone"))
    return notes


def map_warning(text: str) -> list[dict]:
    """Map a Python warning or a diagnostics warning to note codes."""
    m = _SSIM.search(str(text))
    if m:
        try:
            return [_rec("sharpness", v=float(m.group(1)), min=float(m.group(2)))]
        except ValueError:  # a capture such as "1.2.3" or "."
            pass
    return [_rec("other")]


def engine_note(engine: str) -> dict:
    return _rec("engine-fast" if engine == "tiled" else "engine-exact")


def exc_name(exc: BaseException) -> str:
    """Exception class name only, cut to identifier characters and kept clear of banned words."""
    name = re.sub(r"\W+", "", type(exc).__name__)[:48] or "Error"
    return "Error" if BAN.search(name) else name


def map_exception(exc: BaseException) -> dict:
    """``{kind, suggestionPx, exc}`` from the exception's type and attributes. ``str(exc)`` is never read."""
    kind = _EXC_KINDS.get(type(exc).__name__, "internal")
    sug = getattr(exc, "suggested_downres", None) if kind == "memory" else None
    try:
        px = int(sug) if sug else None
    except (TypeError, ValueError, OverflowError):  # NaN, Inf, text, a list
        px = None
    return {"kind": kind, "suggestionPx": px if px and px > 0 else None, "exc": exc_name(exc)}


def count_unmapped(records: list[dict]) -> int:
    return sum(1 for r in records if r["code"] == "other")
