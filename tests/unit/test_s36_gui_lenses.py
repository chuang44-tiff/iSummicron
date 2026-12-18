"""LensEntry from the shipped tensors' own metadata."""
from summicron.gui import lenses


def test_shipped_lenses():
    rows = {e.id: e for e in lenses.list_lenses()}
    assert set(rows) >= {"35", "50"}
    assert rows["35"].focal_mm == 35.0 and rows["35"].f_number == 2.0 and rows["35"].name == "35 mm"
    assert rows["50"].focal_mm == 50.0 and rows["50"].f_number == 2.0
    for e in rows.values():
        assert e.aperture_assumed is True
        assert "\n" not in e.citation and "(" not in e.citation and e.citation
        assert "\n" not in e.line1 + e.line2 and e.line1 == "Ray-traced with optiland" and e.line2
        j = e.as_json()
        assert j["stripUrl"] is None
        assert "aperture_note" not in str(j).lower() and "--" not in str(j)


def test_tolerates_missing_keys_and_schema2():
    e = lenses.entry_from_meta("x", {"schema_version": "2.0", "efl_mm": 85.0, "epd_mm": 30.0})
    assert e.f_number == 2.83 and e.citation == "" and e.aperture_assumed is False
    e = lenses.entry_from_meta("y", {})
    assert e.focal_mm == 0.0 and e.f_number == 0.0


def test_citation_shortened():
    assert lenses.shorten_citation("a  b\nc (licence; public domain)") == "a b c"


def test_card_lines_are_fixed_short_and_brand_free():
    rows = {e.id: e for e in lenses.list_lenses()}
    assert (rows["35"].line1, rows["35"].line2) == ("Ray-traced with optiland", "US patent 3,006,249, Ex. II")
    assert (rows["50"].line1, rows["50"].line2) == ("Ray-traced with optiland", "Double-Gauss sample design")
    assert rows["35"].citation.startswith("ray-traced from the expired US patent 3,006,249")
    assert lenses.card_lines("") == ("", "")
    assert lenses.card_lines("Synthetic test lens, no renders") == ("Synthetic test lens, no renders", "")
    assert all(len(e.line1) <= 36 and len(e.line2) <= 36 for e in rows.values())
