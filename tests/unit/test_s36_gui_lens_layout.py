"""s36: the lens-chooser layout drawings (RULINGS 2026-12-06): static SVGs, made offline, one per shipped lens."""
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from summicron.gui import lenses

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "summicron" / "gui" / "web"
LAY = WEB / "lenses"
ART = REPO / "summicron" / "_artifacts"
NPZ = {"35": "psf_lens35_us3006249_fu0.4.npz", "50": "psf_lens50_doublegauss_fu0.4.npz",
       "petzval35": "psf_lenspetzval35_us2500046_fu0.4.npz", "petzval85": "psf_lenspetzval85_us2500046_fu0.4.npz"}
UNIT = 10.0  # drawing units per mm (generator constant)
NS = "{http://www.w3.org/2000/svg}"


def _tree(key):
    return ET.parse(LAY / f"lens{key}.svg").getroot()


@pytest.mark.parametrize("key", sorted(NPZ))
def test_svg_is_plain_monochrome(key):
    f = LAY / f"lens{key}.svg"
    assert f.stat().st_size < 10_000
    raw = f.read_text()
    root = ET.fromstring(raw)
    assert root.tag == NS + "svg"
    assert not [e for e in root.iter() if e.tag in (NS + "text", NS + "tspan", NS + "style", NS + "image", NS + "script")]
    assert root.get("stroke") == "currentColor"
    colours = {v for e in root.iter() for k, v in e.attrib.items() if k in ("stroke", "fill", "color", "stop-color")}
    assert colours <= {"currentColor", "none"}, colours
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgb|font|href|foreignObject|<script|<use|<a[ >]", raw, re.I)
    allowed = {"xmlns", "viewBox", "fill", "stroke", "stroke-width", "stroke-opacity", "stroke-linecap",
               "stroke-linejoin", "vector-effect", "aria-hidden", "class", "id", "d"}
    assert {e.tag for e in root.iter()} <= {NS + t for t in ("svg", "g", "path")}
    bad = {(e.tag, k) for e in root.iter() for k in e.attrib if k not in allowed}
    assert not bad, bad
    vb = [float(v) for v in root.get("viewBox").split()]
    assert len(vb) == 4 and vb[2] > 0 and vb[3] > 0


def test_both_drawings_share_one_mm_scale():
    """1 mm = 10 units in both: each viewBox height is its tallest glass (plus stop ticks, rays and a margin) in mm x 10."""
    for k, npz in NPZ.items():
        vb = [float(v) for v in _tree(k).get("viewBox").split()]
        sd_max = float(np.max(np.load(ART / npz)["sd_mm"][1:]))
        assert 2 * sd_max * UNIT <= vb[3] <= 2 * (sd_max + 8) * UNIT, (k, vb[3])
    w = {k: float(_tree(k).get("viewBox").split()[2]) for k in NPZ}
    assert w["50"] > w["35"]


def _drawn_sd(key):
    """Per-surface semi-diameter (mm) read back from the drawing: arc/line start y, stop tick inner end."""
    out = {}
    for p in _tree(key).iter(NS + "path"):
        pid = p.get("id")
        if not pid:
            continue
        m = re.match(r"M(-?[\d.]+) (-?[\d.]+)", p.get("d"))
        out[int(pid[1:])] = abs(float(m.group(2))) / UNIT
    return out


@pytest.mark.parametrize("key", sorted(NPZ))
def test_drawn_semi_diameters_match_the_tensor(key):
    sd = np.load(ART / NPZ[key])["sd_mm"]
    drawn = _drawn_sd(key)
    assert sorted(drawn) == list(range(1, len(sd))), (sorted(drawn), len(sd))  # every optic surface (index 0 unused)
    for i, h in drawn.items():
        assert h == pytest.approx(float(sd[i]), abs=0.01), (key, i)
    assert max(drawn.values()) == pytest.approx(float(np.max(sd[1:])), abs=0.01)


def _conda_optiland():
    if shutil.which("conda") is None:
        return False
    r = subprocess.run(["conda", "run", "-n", "optiland", "python", "-c", "import optiland"], capture_output=True)
    return r.returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(not (REPO / "scripts" / "s36" / "make_lens_layouts.py").is_file(),
                    reason="scripts/s36/make_lens_layouts.py absent")
def test_generator_is_deterministic_and_matches_shipped(tmp_path):
    if not _conda_optiland():
        pytest.skip("the optiland conda env is not available")
    gen = REPO / "scripts" / "s36" / "make_lens_layouts.py"
    for sub in ("a", "b"):
        r = subprocess.run(["conda", "run", "-n", "optiland", "python", str(gen), "--out", str(tmp_path / sub)],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-400:]
    for key in NPZ:
        a = (tmp_path / "a" / f"lens{key}.svg").read_bytes()
        assert a == (tmp_path / "b" / f"lens{key}.svg").read_bytes()
        assert a == (LAY / f"lens{key}.svg").read_bytes(), "shipped drawing is stale: re-run the generator"


def test_page_checks_the_svg_before_inlining():
    js = (WEB / "app.js").read_text()
    assert "DOMParser" in js and "safeSvg(t)" in js
    for word in ("script", "foreignobject", "href", "parsererror"):
        assert word in js.split("function safeSvg")[1].split("function layoutSvg")[0].lower(), word


@pytest.mark.parametrize("key", sorted(NPZ))
def test_ray_bodies_stop_where_the_tails_begin(key):
    """The run-on behind the last surface is the three fading pieces only: no body path reaches past the first tail piece."""
    g = _tree(key).find(f"{NS}g[@class='r']")
    body, *tails = list(g)
    xs = lambda path: [float(v) for v in re.findall(r"(-?[\d.]+) -?[\d.]+", path.get("d"))]  # noqa: E731
    assert len(tails) == 3 and all(len(t) == len(body) for t in tails)
    for p, t0 in zip(body, tails[0], strict=True):  # same ray order in every group
        assert xs(p)[-1] <= xs(t0)[0] + 0.01, (xs(p)[-1], xs(t0)[0])



def test_page_maps_every_lens_id_to_an_existing_svg():
    js = (WEB / "app.js").read_text()
    assert '"lenses/lens" + id + ".svg"' in js  # the convention the page uses
    ids = [e.id for e in lenses.list_lenses()]
    assert ids
    for lens_id in ids:
        assert (LAY / f"lens{lens_id}.svg").is_file(), lens_id


def test_page_tolerates_a_missing_drawing():
    """A text guard only (it greps app.js and app.css; the missing-file behaviour itself is checked in the real window)."""
    js = (WEB / "app.js").read_text()
    assert "if (svg) el.innerHTML = svg" in js and ".catch(() => null)" in js
    css = (WEB / "app.css").read_text()
    assert ".lens .lay:empty { display: none; }" in css
    assert ".lens .lay { display: none;" in css  # unselected cards show no drawing


def test_drawing_never_rests_invisible():
    """No animation or transparency can leave the selected card's drawing at opacity 0 (a keyframe fade did, in the real window)."""
    css = (WEB / "app.css").read_text()
    rules = re.findall(r"([^{}]*\.lay[^{}]*)\{([^}]*)\}", css)
    assert rules
    for sel, body in rules:
        assert not re.search(r"opacity\s*:\s*0(\.0*)?\s*(;|$)", body), sel
        assert "animation" not in body, sel
        assert "visibility" not in body, sel
    assert "layfade" not in css


def test_short_window_shrinks_the_drawing():
    css = (WEB / "app.css").read_text()
    m = re.search(r"@media \(max-height: 660px\) \{([^@]*?)\}\s*\}?", css)
    assert m, "no max-height: 660px rule"
    body = css[m.start():css.index("\n", m.start())]
    assert ".lens .lay { max-height: 96px; }" in body and ".lens .lay svg { height: 96px; }" in body
    assert "opacity" not in body and "animation" not in body
    assert css.index(".lens .lay svg { display: block; height: 140px;") < m.start()  # the media rule wins by coming later
