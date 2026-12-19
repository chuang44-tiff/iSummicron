"""s38 WP-B adversarial: two or more lenses with one focal length and f-number must not clash.

The rule under attack is ``lenses.with_tags`` (export file name via ``identity.export_name``) and the
page's ``LENSTAG`` block (export row label, stale-lens message). Real bugs are ``xfail(strict=True)``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from _s36_adv import make_bridge

from summicron.gui import _core, bridge, identity, lenses

PETZVAL = "Petzval-type objective, ray-traced with optiland from the expired US patent 2,500,046, Fig. 2 example"
UI_BAN = re.compile(r"summicron|leica|leitz|--[a-z]|ISUMMICRON_|pip install", re.I)
LENSES_35_50 = (
    '[{"id": "35", "name": "35 mm", "focalMm": 35.0, "fNumber": 2.0, "citation": "ray-traced from the expired US patent '
    '3,006,249, Example II, using optiland", "line1": "Ray-traced with optiland", "line2": "US patent 3,006,249, Ex. II", '
    '"apertureAssumed": true, "stripUrl": null}, {"id": "50", "name": "50 mm", "focalMm": 50.0, "fNumber": 2.0, "citation": '
    '"50 mm f/2 double-Gauss, ray-traced with optiland, sample design", "line1": "Ray-traced with optiland", "line2": '
    '"Double-Gauss sample design", "apertureAssumed": true, "stripUrl": null}]')


def ent(lens_id, focal=35.0, fnum=2.0, citation=PETZVAL):
    return lenses.entry_from_meta(lens_id, {"efl_mm": focal, "epd_mm": focal / fnum, "apertures_assumed": True,
                                            "lens_citation": citation})


def shipped():
    """The required shipped subset (lens 35, lens 50); further registry keys are not these tests' business (s39b TL10)."""
    es = [e for e in lenses.list_lenses() if e.id in ("35", "50")]
    assert [e.id for e in es] == ["35", "50"]
    return es


def names(entries, stem="IMG.HEIC"):
    return [identity.export_name(stem, e.focal_mm, e.f_number, e.tag) for e in lenses.with_tags(entries)]


# ---------------------------------------------------------------- Python rule

def test_three_lenses_share_a_focal_all_names_distinct():
    n = names([*shipped(), ent("a35"), ent("b35")])
    assert len(set(n)) == len(n), n
    assert n[:2] == ["IMG-35mm-f2.jpg", "IMG-50mm-f2.jpg"]


def test_twin_id_equal_to_another_lenses_focal_string():
    # a 35 mm lens whose id is "50", next to the real 35: tagged "50", the real 50 stays plain
    rows = lenses.with_tags([*shipped(), ent("50x"), ent("x")])  # sanity on the shipped pair first
    assert [e.tag for e in rows][:2] == ["", ""]
    e35, e50 = shipped()
    pair = lenses.with_tags([e35, ent("50")])
    assert [e.tag for e in pair] == ["", "50"]
    # a 50 mm lens whose id is "35", next to the real 50: it is tagged, the real 50 is not
    pair = lenses.with_tags([ent("35", focal=50.0), e50])
    assert [e.tag for e in pair] == ["35", ""]
    assert len(set(names([e35, ent("50"), e50]))) == 3


def test_50_twin_is_tagged_and_50_is_not():
    rows = lenses.with_tags([*shipped(), ent("dg50", focal=50.0, citation="")])
    assert [e.tag for e in rows] == ["", "", "dg50"]


@pytest.mark.parametrize("other,clash", [(2.8, False), (2.04, True), (1.95, False), (2.06, False)])
def test_f_number_text_decides_the_clash(other, clash):
    rows = lenses.with_tags([shipped()[0], ent("t35", fnum=other)])
    assert bool(rows[1].tag) is clash
    n = names([shipped()[0], ent("t35", fnum=other)])
    assert len(set(n)) == 2, n


def test_with_tags_is_idempotent_and_keeps_order():
    once = lenses.with_tags([*shipped(), ent("a35"), ent("b35")])
    assert lenses.with_tags(once) == once
    assert [e.id for e in once] == ["35", "50", "a35", "b35"]


@pytest.mark.parametrize("ids", [
    ("pv/35", "pv 35"),       # punctuation sanitises to the same tag
    ("pv:35", "pv-35"),
    ("ä", "ö"),     # non-ASCII ids both become "lens"
    ("", " "),                # empty and whitespace ids both become "lens"
], ids=["slash-space", "colon-dash", "unicode", "empty-blank"])
def test_ids_that_sanitise_to_one_tag_still_get_distinct_names(ids):
    n = names([shipped()[0], *(ent(i) for i in ids)])
    assert len(set(n)) == len(n), n


def test_ids_differing_only_in_case_get_distinct_names_on_macos():
    n = names([shipped()[0], ent("PV35"), ent("pv35")])
    assert len({s.casefold() for s in n}) == len(n), n


def test_unicode_id_with_digits_keeps_a_safe_tag():
    (_, t) = lenses.with_tags([shipped()[0], ent("π35")])
    assert t.tag == "35" and identity.export_name("IMG", 35, 2, t.tag) == "IMG-35mm-f2-35.jpg"


def test_tag_cannot_escape_the_directory_or_add_an_extension():
    for i in ("../../x", "a/b", "x.jpg", "..", "con.", "a\\b", "\x00z"):
        (_, t) = lenses.with_tags([shipped()[0], ent(i)])
        n = identity.export_name("IMG", 35, 2, t.tag)
        assert re.fullmatch(r"IMG-35mm-f2-[A-Za-z0-9_-]+\.jpg", n), (i, n)


def test_stem_already_ending_in_the_tag_does_not_collide():
    pv = lenses.with_tags([shipped()[0], ent("petzval35")])[1]
    a = identity.export_name("IMG-35mm-f2-petzval35.HEIC", 35, 2, "")
    b = identity.export_name("IMG.HEIC", 35, 2, pv.tag)
    assert a == "IMG-35mm-f2-petzval35-35mm-f2.jpg" and b == "IMG-35mm-f2-petzval35.jpg" and a != b


def test_brand_or_option_id_reaches_the_file_name():
    """The tag collapses repeated dashes, so an option-like id does not trip the text fence in the saved file name."""
    (_, t) = lenses.with_tags([shipped()[0], ent("a--b")])
    assert t.tag == "a-b" and not UI_BAN.search(identity.export_name("IMG", 35, 2, t.tag))


# ---------------------------------------------------------------- bridge

def test_bridge_list_lenses_is_byte_identical_and_untagged(tmp_path):
    b, _ = make_bridge(tmp_path)
    try:
        rows = b.listLenses()
        rows = [r for r in rows if r["id"] in ("35", "50")]  # s39b TL10: the pair is a required subset of the registry
        assert json.dumps(rows) == LENSES_35_50
        assert all("tag" not in r for r in rows)
    finally:
        b._close()


def test_bridge_six_lenses_flag_adds_no_tag(tmp_path):
    b, _ = make_bridge(tmp_path)
    try:
        b.debugForce("six-lenses")
        rows = b.listLenses()
        assert len(rows) == len(_core.lens_ids()) + 4
        # the stub's synthetic lenses (and the pair) add no tag; a registry twin of a shipped lens is tagged by design
        assert all("tag" not in r for r in rows if r["id"] in ("35", "50") or r["id"] not in _core.lens_ids())
        assert json.dumps(rows[:2]) == LENSES_35_50
    finally:
        b._close()


def _saved(tmp_path, monkeypatch, lens_id, entries, photo="Demo_input.HEIC"):
    monkeypatch.setattr(lenses, "list_lenses", lambda: lenses.with_tags(entries))
    offered = []
    b, _ = make_bridge(tmp_path)
    try:
        monkeypatch.setattr(b, "_dialogs", {"save": lambda name: offered.append(name)})
        monkeypatch.setattr(bridge, "_is_id", lambda v: True)
        b._jobs["j1"] = SimpleNamespace(lens_id=lens_id)
        b._held["j1"] = {"path": "unused", "name": photo}
        assert b.saveFullSize("j1") == {"cancelled": True}
    finally:
        b._jobs.pop("j1", None), b._held.pop("j1", None)
        b._close()
    return offered[0]


def test_bridge_three_way_twins_offer_three_names(tmp_path, monkeypatch):
    es = [*shipped(), ent("a35"), ent("b35")]
    got = [_saved(tmp_path / i, monkeypatch, i, es) for i in ("35", "a35", "b35")]
    assert got == ["Demo_input-35mm-f2.jpg", "Demo_input-35mm-f2-a35.jpg", "Demo_input-35mm-f2-b35.jpg"]


def test_bridge_unknown_lens_falls_back_to_plain_35(tmp_path, monkeypatch):
    es = [*shipped(), ent("a35")]
    assert _saved(tmp_path, monkeypatch, "nope", es) == "Demo_input-35mm-f2.jpg"


# ---------------------------------------------------------------- page JS (JavaScriptCore)

@pytest.fixture(scope="module")
def page():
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

    def run(expr):
        ctx = ctx_cls.alloc().init()
        v = ctx.evaluateScript_("var window = {};\n" + strings + "\nconst STR = window.STR;\n" + esc + "\n" + helpers + block +
                                "\nJSON.stringify((() => { return " + expr + "; })())")
        assert ctx.exception() is None, ctx.exception().toString()
        return json.loads(v.toString())
    return run


def _rows(entries):
    return [e.as_json() for e in lenses.with_tags(entries)]


def _label(rows, i):
    return f"LENSTAG.exportLabel('IMG', {json.dumps(rows)}.find((l) => l.id === {json.dumps(i)}), fnum)"


def _stale(rows, a, b):
    r = json.dumps(rows)
    return (f"fmt('S-GRADE-STALE-LENS', LENSTAG.staleParams({r}.find((l) => l.id === {json.dumps(a)}), "
            f"{r}.find((l) => l.id === {json.dumps(b)})))")


def N(mm):
    return f'<span class="n">{mm}<span class="u">mm</span></span>'


@pytest.mark.parametrize("tag", ["__missing__", None, ""])
def test_page_tag_missing_null_or_empty_is_plain(page, tag):
    row = shipped()[0].as_json()
    if tag != "__missing__":
        row["tag"] = tag
    assert page(_label([row], "35")) == "IMG-35mm-f2.jpg"
    assert page(_stale([row], "35", "35")) == f"Shows {N(35)}. {N(35)} is rendering."


def test_page_null_lenses_do_not_throw(page):
    assert page("fmt('S-GRADE-STALE-LENS', LENSTAG.staleParams(undefined, null))") == "Shows  mm.  mm is rendering."  # same double space as 7a95472
    assert page("LENSTAG.exportLabel('IMG', undefined, fnum)") == "IMG-mm.jpg"


def test_page_two_tagged_twins_from_one_patent_are_told_apart(page):
    rows = _rows([*shipped(), ent("pv35a"), ent("pv35b")])
    assert [r.get("tag") for r in rows] == [None, None, "pv35a", "pv35b"]
    a, b = page(_stale(rows, "pv35a", "pv35b")), page(_stale(rows, "pv35b", "pv35a"))
    assert a != b, a
    assert page(_label(rows, "pv35a")) != page(_label(rows, "pv35b"))


def test_page_twins_with_generic_card_are_told_apart(page):
    rows = _rows([shipped()[0], ent("g1", citation="ray-traced with optiland"), ent("g2", citation="ray-traced with optiland")])
    assert page(_label(rows, "g1")) != page(_label(rows, "g2"))


def test_page_never_shows_a_raw_id(page):
    rows = _rows([shipped()[0], ent("pv35-internal", citation="")])
    s = page(_stale(rows, "35", "pv35-internal"))
    assert "pv35-internal" not in s, s  # the row label is the file name, which does carry the tag


def test_page_card_text_is_escaped_in_the_stale_message(page):
    row = ent("x35").as_json() | {"tag": "x35", "line2": "<img src=x onerror=1>&"}
    s = page(_stale([shipped()[0].as_json(), row], "35", "x35"))
    assert "<img" not in s and "&lt;img" in s


def test_page_stale_message_carries_no_banned_text(page):
    rows = _rows([*shipped(), ent("petzval35")])
    for a in ("35", "50", "petzval35"):
        for b in ("35", "50", "petzval35"):
            assert not UI_BAN.search(page(_stale(rows, a, b)))


# ---------------------------------------------------------------- auditor items

@pytest.mark.parametrize("photo", ["Demo_input.HEIC", "my photo (2).heic", ".hidden.heic", "a.b.c.jpg", "Éte \u65e5\u672c #1.heic",
                                   "...", "no_extension", "x;y&z.heic"])
@pytest.mark.parametrize("lens", [("35", 35.0, 2.0), ("petzval35", 35.0, 2.0), ("f14", 35.0, 1.4), ("half", 36.5, 2.0)])
def test_page_row_label_is_the_file_name_the_dialog_offers(page, photo, lens):
    e = lenses.with_tags([shipped()[0], ent(lens[0], focal=lens[1], fnum=lens[2])])[1]
    app = (Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web" / "app.js").read_text()
    strip = re.search(r"S\.photo\.name\.replace\((.*?)\) : \"photo\"", app).group(1)
    got = page(f"LENSTAG.exportLabel({json.dumps(photo)}.replace({strip}), {json.dumps(e.as_json())}, fnum)")
    assert got == identity.export_name(photo, e.focal_mm, e.f_number, e.tag)


def test_every_registry_id_is_fence_clean_and_gives_a_clean_file_name():
    ids = _core.lens_ids()
    assert ids
    for e in lenses.list_lenses():
        assert e.id in ids and not UI_BAN.search(e.id), e.id
        name = identity.export_name("IMG.HEIC", e.focal_mm, e.f_number, e.tag)
        assert not UI_BAN.search(name) and re.fullmatch(r"IMG-\d+mm-f[\d.]+(-[A-Za-z0-9_-]+)?\.jpg", name), name


def test_bridge_synthetic_twin_exports_with_its_tag(tmp_path, monkeypatch):
    """The stub's synthetic lenses are honoured by the export: a real 75 mm makes demo-75 a twin."""
    es = [*shipped(), ent("real75", focal=75.0)]
    monkeypatch.setattr(lenses, "list_lenses", lambda: lenses.with_tags(es))
    offered = []
    b, _ = make_bridge(tmp_path)
    try:
        b.debugForce("six-lenses")
        monkeypatch.setattr(b, "_dialogs", {"save": lambda name: offered.append(name)})
        monkeypatch.setattr(bridge, "_is_id", lambda v: True)
        assert [r.get("tag") for r in b.listLenses() if r["focalMm"] == 75.0] == ["real75", "demo-75"]
        b._jobs["j1"] = SimpleNamespace(lens_id="demo-75")
        b._held["j1"] = {"path": "unused", "name": "IMG.HEIC"}
        assert b.saveFullSize("j1") == {"cancelled": True}
    finally:
        b._jobs.pop("j1", None), b._held.pop("j1", None)
        b._close()
    assert offered == ["IMG-75mm-f2-demo-75.jpg"]
