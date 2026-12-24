"""Lens rack metadata from crafted npz files on disk (through ``_core.lens_meta``)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _s36_adv import make_bridge

from summicron.gui import _core, bridge, lenses

APERTURE_NOTE = "Fu-rule stylised clear semi-diameters derived on the reference prescription given by --patent-lens"


def _npz(tmp_path, name, **keys):
    p = tmp_path / f"{name}.npz"
    np.savez(p, kernels=np.zeros((1, 1, 3, 3), np.float32), **{k: np.asarray(v) for k, v in keys.items()})
    return p


@pytest.fixture
def rack(tmp_path, monkeypatch):
    """Point the registry at crafted npz files: ``rack(id=path, ...)``."""
    def use(**paths):
        monkeypatch.setattr(_core, "lens_ids", lambda: list(paths))
        monkeypatch.setattr(_core, "tensor_path", lambda k: paths[k])
        return lenses.list_lenses()
    return use


def test_aperture_note_never_read_or_forwarded(tmp_path, rack):
    p = _npz(tmp_path, "a", efl_mm=35.0, epd_mm=17.5, lens_citation="ray-traced", apertures_assumed=True,
             aperture_note=APERTURE_NOTE, schema_version="1.0")
    rows = rack(a=p)
    assert "aperture_note" not in _core._META_KEYS
    blob = json.dumps([r.as_json() for r in rows])
    assert "patent-lens" not in blob and "--" not in blob and "Fu-rule" not in blob


def test_shipped_npz_aperture_note_is_not_in_list_lenses():
    blob = json.dumps([e.as_json() for e in lenses.list_lenses()])
    for k in _core.lens_ids():
        with np.load(_core.tensor_path(k), allow_pickle=False) as z:
            if "aperture_note" in z.files:
                note = str(z["aperture_note"])
                assert note not in blob and note[:30] not in blob


def test_npz_with_only_kernels(tmp_path, rack):
    rows = rack(bare=_npz(tmp_path, "bare"))
    j = rows[0].as_json()
    assert j["id"] == "bare" and j["focalMm"] == 0.0 and j["fNumber"] == 0.0 and j["citation"] == ""
    assert j["apertureAssumed"] is False and j["stripUrl"] is None


@pytest.mark.parametrize("epd", [0.0, -3.0])
def test_epd_zero_or_negative_gives_f_number_zero_no_crash(tmp_path, rack, epd):
    rows = rack(z=_npz(tmp_path, "z", efl_mm=35.0, epd_mm=epd))
    assert rows[0].f_number == 0.0 and rows[0].focal_mm == 35.0
    # note: the page prints fnum(0) as "f/0"; recorded in the report, not asserted


def test_schema_2_tolerated_with_extra_keys(tmp_path, rack):
    p = _npz(tmp_path, "s2", schema_version="2.0", efl_mm=85.0, epd_mm=30.0, lens_citation="x",
             apertures_assumed=False, new_v2_key=np.arange(5), framing_equiv_focal_mm=24.0)
    r = rack(s2=p)[0]
    assert r.f_number == 2.83 and r.focal_mm == 85.0 and r.aperture_assumed is False


def test_scalar_strings_and_bytes_are_coerced(tmp_path, rack):
    r = rack(s=_npz(tmp_path, "s", efl_mm="50", epd_mm="25", apertures_assumed=1))[0]
    assert r.focal_mm == 50.0 and r.f_number == 2.0 and r.aperture_assumed is True


@pytest.mark.parametrize("efl", [np.nan, np.inf], ids=["nan", "inf"])
def test_non_finite_efl_does_not_break_the_rack(tmp_path, rack, efl):
    rows = rack(n=_npz(tmp_path, "n", efl_mm=efl, epd_mm=17.5))
    assert rows[0].f_number == 0.0


@pytest.mark.parametrize("val", ["n/a", [35.0]], ids=["text", "array1"])
def test_badly_typed_efl_falls_back(tmp_path, rack, val):
    rows = rack(b=_npz(tmp_path, "b", efl_mm=val, epd_mm=17.5))
    assert rows[0].focal_mm == 0.0 or rows[0].focal_mm == 35.0


@pytest.mark.parametrize("cit", [
    "line one\nline two\r\nline three\tand (licence; MIT)",
    "a b c\x0bd\x0ce",
    "  (only a parenthetical)  ",
    "ray-traced from the expired US patent 3,006,249, Example II, using optiland (US 3,006,249 is expired; public domain)",
    "x" * 5000,
])
def test_citation_is_always_one_line(tmp_path, rack, cit):
    r = rack(c=_npz(tmp_path, "c", efl_mm=35.0, epd_mm=17.5, lens_citation=cit))[0]
    assert r.citation == r.citation.strip()
    assert not any(ch in r.citation for ch in "\n\r\t\x0b\x0c  \x85")
    assert "  " not in r.citation


def test_shipped_citations_are_one_line_and_fence_clean():
    import re

    for e in lenses.list_lenses():
        assert e.citation and "\n" not in e.citation
        assert not re.search(r"summicron|leica|leitz|--[a-z]", e.citation, re.I)


def test_npz_with_pickled_object_is_never_unpickled_or_forwarded(tmp_path, rack):
    p = tmp_path / "pk.npz"
    np.savez(p, efl_mm=np.array([{"evil": 1}], dtype=object), lens_citation=np.array([{"evil": 2}], dtype=object))
    try:
        rows = rack(pk=p)
    except ValueError:  # allow_pickle=False refusal: acceptable today
        return
    assert "evil" not in json.dumps([r.as_json() for r in rows])


def test_bridge_list_lenses_six_lenses_has_no_note(tmp_path):
    b, _ = make_bridge(tmp_path)
    try:
        b.debugForce("six-lenses")
        rows = b.listLenses()
        assert len(rows) == len(_core.lens_ids()) + 4  # the registry plus the stub's four synthetic lenses (s39b TL10)
        for r in rows:
            keys = set(r) if r["id"] in ("35", "50") else set(r) - {"tag", "shownAs", "design", "maxLongEdge"}
            assert keys == {"id", "name", "focalMm", "fNumber", "citation", "line1", "line2", "apertureAssumed", "stripUrl"}
            assert ("maxLongEdge" in r) == (_core.lens_cap_px(r["id"]) is not None)  # s41: the key is there iff the lens has a cap
            assert "\n" not in r["citation"]
    finally:
        b._close()


# ---- two lenses with one focal length and f-number (s38 P1-GUI, items 8-10) ----

# ``json.dumps`` of the listLenses rows as shipped at 7a95472: the two lenses must not move by a byte.
LENSES_35_50 = (
    '[{"id": "35", "name": "35 mm", "focalMm": 35.0, "fNumber": 2.0, "citation": "ray-traced from the expired US patent '
    '3,006,249, Example II, using optiland", "line1": "Ray-traced with optiland", "line2": "US patent 3,006,249, Ex. II", '
    '"apertureAssumed": true, "stripUrl": null}, {"id": "50", "name": "50 mm", "focalMm": 50.0, "fNumber": 2.0, "citation": '
    '"50 mm f/2 double-Gauss, ray-traced with optiland, sample design", "line1": "Ray-traced with optiland", "line2": '
    '"Double-Gauss sample design", "apertureAssumed": true, "stripUrl": null}]')

PETZVAL_CITATION = ("Petzval-type objective, ray-traced with optiland from the expired US patent 2,500,046, Fig. 2 example")


def _third_entry(lens_id="petzval35", **meta):
    """A synthetic same-focal, same-f-number lens from metadata only: no npz, no registry entry."""
    return lenses.entry_from_meta(lens_id, {"efl_mm": 35.0, "epd_mm": 17.5, "apertures_assumed": True,
                                            "lens_citation": PETZVAL_CITATION, **meta})


SHIPPED_IDS = ("35", "50")  # s39b (TL10): the required subset of the registry; further registry keys are not these tests' business


def _shipped_entries():
    es = [e for e in lenses.list_lenses() if e.id in SHIPPED_IDS]
    assert [e.id for e in es] == list(SHIPPED_IDS)
    return es


def _rows(*extra):
    """The page's rows for the shipped lenses plus ``extra``, tagged by the one clash rule."""
    return [e.as_json() for e in lenses.with_tags([*_shipped_entries(), *extra])]


def _shipped_rows():
    return [e.as_json() for e in _shipped_entries()]


def test_shipped_rows_are_byte_identical():
    assert json.dumps(_shipped_rows()) == LENSES_35_50


@pytest.mark.parametrize("citation,line2", [
    (PETZVAL_CITATION, "US patent 2,500,046"),
    ("ray-traced from US patent 2,500,046, using optiland", "US patent 2,500,046"),
    ("ray-traced with optiland from US patent 7", "US patent 7"),
    ("ray-traced from US patent 3,006,249, Example II, using optiland", "US patent 3,006,249, Ex. II"),
    ("ray-traced with optiland, no number given", ""),
])
def test_card_line_two_for_patents_with_and_without_an_example(citation, line2):
    assert lenses.card_lines(citation) == ("Ray-traced with optiland", line2)


def test_third_lens_card_is_not_blank():
    row = _third_entry().as_json()
    assert (row["line1"], row["line2"], row["focalMm"], row["fNumber"]) == ("Ray-traced with optiland", "US patent 2,500,046", 35.0, 2.0)


@pytest.fixture(scope="module")
def page():
    """The page's own LENSTAG block, formatter and strings, run in JavaScriptCore (macOS only)."""
    objc = pytest.importorskip("objc")
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework")
    if not jsc.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(jsc))
    ctx_cls = objc.lookUpClass("JSContext")
    web = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web"
    app, strings = (web / "app.js").read_text(), (web / "strings.js").read_text()
    esc = re.search(r"^const esc = .*$", app, re.M).group(0)
    helpers = app[app.index("const html = (h)"):app.index("function setS()")]
    block = re.search(r"/\* <lens-tag>.*?\*/\n(.*?)/\* </lens-tag> \*/", app, re.S).group(1)

    def run(expr: str):
        ctx = ctx_cls.alloc().init()
        v = ctx.evaluateScript_("var window = {};\n" + strings + "\nconst STR = window.STR;\n" + esc + "\n" + helpers + block +
                                "\nJSON.stringify((() => { return " + expr + "; })())")
        exc = ctx.exception()
        assert exc is None, f"JS exception: {exc and exc.toString()}"
        return json.loads(v.toString())
    return run


def _name(rows, lens_id):
    return f"LENSTAG.exportLabel('IMG', {json.dumps(rows)}.find((l) => l.id === '{lens_id}'), fnum)"


def _msg(rows, shown, wanted):
    r = json.dumps(rows)
    return (f"fmt('S-GRADE-STALE-LENS', LENSTAG.staleParams({r}.find((l) => l.id === '{shown}'), "
            f"{r}.find((l) => l.id === '{wanted}')))")


def _num(mm):
    return f'<span class="n">{mm}<span class="u">mm</span></span>'


def test_shipped_export_names_and_message_are_byte_identical(page):
    rows = _shipped_rows()
    assert page(_name(rows, "35")) == "IMG-35mm-f2.jpg"
    assert page(_name(rows, "50")) == "IMG-50mm-f2.jpg"
    assert page(_msg(rows, "35", "50")) == f"Shows {_num(35)}. {_num(50)} is rendering."
    assert page(_msg(rows, "50", "35")) == f"Shows {_num(50)}. {_num(35)} is rendering."


def _register_twin_of_50(monkeypatch, key="twin50"):
    """In-memory only: a registry key whose npz is lens 50's file (same focal, same f-number)."""
    from summicron.render import _artifacts as art

    monkeypatch.setitem(art.LENS_ARTIFACTS, key, art.LENS_ARTIFACTS["50"])
    monkeypatch.setitem(art.KERNELS_SHA256, key, art.KERNELS_SHA256["50"])
    monkeypatch.setitem(art.KERNELS_FRONT_SHA256, key, art.KERNELS_FRONT_SHA256["50"])


def test_registry_twin_of_50_leaves_50_byte_identical_and_is_tagged(page, monkeypatch):
    """s39b TL10 condition: a registered same-focal twin never renames or re-describes lens 50."""
    _register_twin_of_50(monkeypatch)
    rows = [e.as_json() for e in lenses.list_lenses()]
    assert [r["id"] for r in rows][:2] == ["35", "50"] and "twin50" in [r["id"] for r in rows]
    assert json.dumps(rows[:2]) == LENSES_35_50 and "tag" not in rows[0] and "tag" not in rows[1]
    twin = next(r for r in rows if r["id"] == "twin50")
    assert twin.get("tag") == "twin50"
    assert page(_name(rows, "50")) == "IMG-50mm-f2.jpg"
    assert page(_name(rows, "twin50")) == "IMG-50mm-f2-twin50.jpg"
    assert "shownAs" not in rows[1] and twin.get("shownAs")
    assert page(_msg(rows, "50", "35")) == f"Shows {_num(50)}. {_num(35)} is rendering."
    assert page(_msg(rows, "35", "50")) == f"Shows {_num(35)}. {_num(50)} is rendering."


def test_same_focal_third_lens_gives_distinct_labels_and_messages(page):
    rows = _rows(_third_entry())
    assert [r.get("tag") for r in rows] == [None, None, "petzval35"]  # lens "35" is never renamed
    labels = [page(_name(rows, i)) for i in ("35", "50", "petzval35")]
    assert labels == ["IMG-35mm-f2.jpg", "IMG-50mm-f2.jpg", "IMG-35mm-f2-petzval35.jpg"]  # the label is the file name
    assert page(_msg(rows, "35", "petzval35")) == f"Shows {_num(35)}. {_num(35)} (Petzval 35 mm) is rendering."
    assert page(_msg(rows, "petzval35", "35")) == f"Shows {_num(35)} (Petzval 35 mm). {_num(35)} is rendering."
    assert "petzval35" not in page(_msg(rows, "35", "petzval35"))


def test_two_twins_with_non_focal_ids_are_both_named(page):
    rows = [e.as_json() for e in lenses.with_tags([_third_entry("a35"), _third_entry("b35", lens_citation="")])]
    assert [r.get("tag") for r in rows] == ["a35", "b35"]
    assert page(_msg(rows, "a35", "b35")) == f"Shows {_num(35)} (A 35 mm). {_num(35)} (B 35 mm) is rendering."  # the design word from the id


def test_same_focal_but_other_f_number_is_not_a_twin(page):
    rows = _rows(_third_entry("slow35", epd_mm=12.5))
    assert not [r for r in rows if "tag" in r]
    assert page(_name(rows, "35")) == "IMG-35mm-f2.jpg" and page(_name(rows, "slow35")) == "IMG-35mm-f2.8.jpg"


def _saved_name(tmp_path, monkeypatch, lens_id, extra=()):
    """The default file name the bridge offers the save dialog (the dialog is then cancelled: nothing is written)."""
    entries = lenses.with_tags([*_shipped_entries(), *extra])
    monkeypatch.setattr(lenses, "list_lenses", lambda: entries)
    offered = []
    b, _ = make_bridge(tmp_path)
    try:
        monkeypatch.setattr(b, "_dialogs", {"save": lambda name: offered.append(name)})
        b._jobs["j1"] = SimpleNamespace(lens_id=lens_id)
        b._held["j1"] = {"path": "unused", "name": "Demo_input.HEIC"}
        monkeypatch.setattr(bridge, "_is_id", lambda v: True)
        assert b.saveFullSize("j1") == {"cancelled": True}
        b._jobs.pop("j1"), b._held.pop("j1")
    finally:
        monkeypatch.undo()
        b._close()
    return offered[0]


@pytest.mark.parametrize("lens_id,want", [("35", "Demo_input-35mm-f2.jpg"), ("50", "Demo_input-50mm-f2.jpg")])
def test_bridge_file_name_for_shipped_lenses_is_unchanged(tmp_path, monkeypatch, lens_id, want):
    assert _saved_name(tmp_path, monkeypatch, lens_id) == want


def test_bridge_file_name_for_a_twin_is_distinct_and_safe(tmp_path, monkeypatch):
    evil = _third_entry("../pe tz:val/35")
    names = [_saved_name(tmp_path / str(i), monkeypatch, lens_id, (evil,)) for i, lens_id in enumerate(("35", evil.id))]
    assert names == ["Demo_input-35mm-f2.jpg", "Demo_input-35mm-f2-pe-tz-val-35.jpg"]
    assert all(re.fullmatch(r"[\w.\- ]+", n) for n in names)


def test_page_uses_the_tag_block():
    app = (Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web" / "app.js").read_text()
    assert "LENSTAG.exportLabel(stem, lens(), fnum)" in app
    assert 'fmt("S-GRADE-STALE-LENS", LENSTAG.staleParams(lensById(p.shown), lens()))' in app


def test_tagged_lens_card_title_carries_the_design_word_plain_lens_unchanged():
    rows = _rows(_third_entry())
    plain, pet = rows[0], rows[2]
    assert json.dumps(rows[:2]) == LENSES_35_50 and "design" not in plain
    assert pet["design"] == "Petzval" and pet["name"] == "Petzval 35 mm" and pet["shownAs"] == "Petzval 35 mm"
    assert pet["focalMm"] == 35.0 and pet["fNumber"] == 2.0  # the page shows: Petzval  35 mm  f/2
    # an id without leading letters, or a word that would copy another lens's title: today's behaviour
    odd = lenses.with_tags([*_shipped_entries(), _third_entry("35b")])[2]
    assert odd.design == "" and odd.name == "35 mm" and odd.shown_as
    dup = lenses.with_tags([_third_entry("pv35"), _third_entry("pv35x")])
    assert [e.design for e in dup] == ["", ""] and [e.name for e in dup] == ["35 mm", "35 mm"]
