"""Lens list for the rack: one ``LensEntry`` per shipped tensor, from its own metadata.

Built from the artifact registry plus the npz scalars (``efl_mm``, ``epd_mm``,
``lens_citation``, ``apertures_assumed``). Tolerant of tensor schema 1.0 and 2.0: a
missing key falls back to a safe value. The npz ``aperture_note`` is never read, never
forwarded (it holds command-line wording).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, replace

from . import _core
from .identity import f_number_text

EXPERIMENTAL = ("petzval85",)   # s42: said on the card, in front of the focal length


@dataclass(frozen=True)
class LensEntry:
    id: str
    name: str
    focal_mm: float
    f_number: float
    citation: str
    line1: str
    line2: str
    aperture_assumed: bool
    tag: str = ""  # set by with_tags() only: this lens must be told apart from another of the same focal length and f-number
    shown_as: str = ""  # with the tag: what the page calls this lens (never the id)
    design: str = ""  # the word shown before the focal length on the card: a tagged lens's design ("Petzval"), or "Experimental"

    def as_json(self) -> dict:
        """The ``listLenses`` row. ``stripUrl`` is always null (field strip is cut); ``tag`` and ``shownAs`` only on a tagged lens, ``maxLongEdge`` only on a lens with a GUI cap."""
        row = {"id": self.id, "name": self.name, "focalMm": self.focal_mm, "fNumber": self.f_number,
                "citation": self.citation, "line1": self.line1, "line2": self.line2, "apertureAssumed": self.aperture_assumed, "stripUrl": None}
        if self.tag:
            row["tag"] = self.tag
            row["shownAs"] = self.shown_as
        if self.design:
            row["design"] = self.design
        cap = _core.lens_cap_px(self.id)
        if cap is not None:
            row["maxLongEdge"] = cap   # a coarse-tensor lens only (additive; contract stays 1)
        return row


def shorten_citation(text: str) -> str:
    """One line: drop a trailing parenthetical (licence and date remarks), tighten the sample-design wording, collapse blanks."""
    one = " ".join(str(text).split())
    one = re.sub(r"\s*\([^)]*\)\s*$", "", one)
    one = re.sub(r"\s+from the optiland sample objective \w+$", ", sample design", one)
    return one.rstrip(" .;,")


_PATENT = re.compile(r"patent\s+(\d[\d,]*),\s*example\s+([ivx]+)\b", re.I)
_PATENT_NUMBER = re.compile(r"patent\s+(\d(?:[\d,]*\d)?)", re.I)  # no example number: the patent alone (a trailing comma is not part of it)


def card_lines(citation: str) -> tuple[str, str]:
    """The two fixed short lines of the lens card, derived from the shortened citation.

    Line 1 says how the PSFs were made; line 2 names the design. The full sentence stays in
    ``citation`` (the row tooltip). A citation of an unknown shape gives (citation, "") so the
    card still says something; an empty one gives two empty lines.
    """
    low = citation.lower()
    m = _PATENT.search(citation)
    if "ray-traced" in low and "optiland" in low:
        l1 = "Ray-traced with optiland"
        if m:
            return l1, f"US patent {m.group(1)}, Ex. {m.group(2).upper()}"
        if "double-gauss" in low and "sample" in low:
            return l1, "Double-Gauss sample design"
        n = _PATENT_NUMBER.search(citation)
        return l1, f"US patent {n.group(1)}" if n else ""
    return citation, ""


def _positive(v) -> float:
    """A positive finite float, else 0.0 (NaN, Inf, text, a (1,) array, zero or negative all drop out)."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        return 0.0
    try:
        v = float(v)
    except ValueError:
        return 0.0
    return v if math.isfinite(v) and v > 0 else 0.0


def entry_from_meta(lens_id: str, meta: dict) -> LensEntry:
    efl = _positive(meta.get("efl_mm"))
    epd = _positive(meta.get("epd_mm"))
    f_number = round(efl / epd, 2) if efl > 0 and epd > 0 else 0.0
    focal = round(efl, 1)
    name = f"{f_number_text(focal)} mm" if focal else str(lens_id)
    citation = shorten_citation(meta.get("lens_citation") or "")
    line1, line2 = card_lines(citation)
    return LensEntry(id=str(lens_id), name=name, focal_mm=focal, f_number=f_number,
                     citation=citation, line1=line1, line2=line2,
                     aperture_assumed=bool(meta.get("apertures_assumed", False)))


def with_tags(entries: list[LensEntry]) -> list[LensEntry]:
    """THE clash rule (the export file name and its row label read ``tag``; the stale-lens message reads ``shown_as``).

    Lenses clash when their export names would carry the same focal length and f-number. A clashing
    lens gets a ``tag`` for the file name, unless its id is just its focal length (lens "35" of
    35 mm): that one keeps its plain name forever. The tag is the id made filename-safe (no repeated
    dashes; "lens" if nothing is left), unique ignoring case ("-2", "-3" in registry order). A
    tagged lens whose id starts with letters also gets a design word (those letters, capitalised:
    "petzval35" -> "Petzval"): its ``name`` becomes "Petzval 35 mm", ``shown_as`` is that name, and the
    row carries ``design`` for the card title; if that title would equal another lens's title it is
    skipped. A lens in ``EXPERIMENTAL`` carries that word too, tagged or not. Otherwise, on
    screen a tagged lens is ``shown_as`` its card's line 2 if no other lens of the clash group has
    the same one, else "line 2 · lens N"; never the id. N is the 1-based place in the clash group in
    registry order and counts EVERY lens of the group, the untagged plain one included (so the first
    twin of lens "35" is "lens 2").
    """
    entries = [replace(e, name=e.name[len(e.design) + 1:], design="") if e.design else e for e in entries]  # idempotent: start from the plain name
    keys = [(int(round(e.focal_mm)), f_number_text(e.f_number)) for e in entries]
    seen = Counter(keys)
    lines = Counter((k, e.line2) for e, k in zip(entries, keys, strict=True))
    place: Counter = Counter()
    used: set[str] = set()
    words = [(m.group(0).capitalize() if (seen[k] > 1 and e.id != str(k[0]) and (m := re.match(r"[A-Za-z]+", e.id))) else "")
             for e, k in zip(entries, keys, strict=True)]
    titles = Counter((f"{w} {e.name}" if w else e.name).casefold() for e, w in zip(entries, words, strict=True))
    words = [(f"{w} experimental" if w else "Experimental") if e.id in EXPERIMENTAL else w
             for e, w in zip(entries, words, strict=True)]
    out = []
    for e, k, word in zip(entries, keys, words, strict=True):
        if word and titles[f"{word} {e.name}".casefold()] > 1:
            word = ""  # the title would copy another lens's: keep the plain name
        place[k] += 1
        tag = shown = ""
        if seen[k] > 1 and e.id != str(k[0]):
            base = re.sub(r"-{2,}", "-", re.sub(r"[^A-Za-z0-9_-]+", "-", e.id)).strip("-") or "lens"
            tag, n = base, 1
            while tag.casefold() in used:
                n += 1
                tag = f"{base}-{n}"
            used.add(tag.casefold())
            shown = e.line2 if e.line2 and lines[k, e.line2] == 1 else " · ".join(filter(None, (e.line2, f"lens {place[k]}")))
        if word:
            e = replace(e, name=f"{word} {e.name}", design=word)
            shown = e.name if tag else ""
        out.append(replace(e, tag=tag, shown_as=shown))
    return out


def list_lenses() -> list[LensEntry]:
    """All shipped lenses, in registry order (a lens added to the registry appears here unchanged)."""
    return with_tags([entry_from_meta(k, _core.lens_meta(k)) for k in _core.lens_ids()])
