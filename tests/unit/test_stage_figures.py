"""Dev-only checks for the 0.5.0 figure staging rule (skipped in the public tree, where scripts/release is absent).

stage_figures.sh copies the README/docs figures into the release assets dir, strips every metadata row
with exiftool, and writes FIGURES.txt; publish_release.sh re-verifies it. The asset list comes from
render_notes.py and is gated by version (no figures below 0.5.0).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
if not (REL / "stage_figures.sh").is_file():
    pytest.skip("scripts/release is not present (public tree)", allow_module_level=True)
if sys.platform != "darwin" or shutil.which("exiftool") is None:
    pytest.skip("needs macOS and exiftool", allow_module_level=True)
sys.path.insert(0, str(REL))
import render_notes as rn  # noqa: E402

PIL = pytest.importorskip("PIL.Image")
PAGE = rn.PAGE
LAYERS = "isummicron_layers.html"


def _pin_line(f: Path, name: str) -> str:
    return f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {name}\n"


def _run(*args, env_extra=None):
    env = dict(os.environ, PUBLISH_PY=sys.executable, **(env_extra or {}))
    return subprocess.run(["bash", str(REL / "stage_figures.sh"), *args], capture_output=True, text=True, env=env)


@pytest.fixture()
def figdir(tmp_path):
    """Synthetic figures carrying a planted EXIF/XMP comment so the strip is observable."""
    d = tmp_path / "figs"
    d.mkdir()
    for i, n in enumerate(rn.FIGURES):
        ext = n.rsplit(".", 1)[1]
        im = PIL.new("RGB", (8, 6), (20 + 8 * i, 200 - 6 * i, 40 + 3 * i))  # distinct bytes per file
        if ext == "jpg":
            im.save(d / n, "JPEG", comment=b"secret-comment")
        elif ext == "png":
            im.save(d / n, "PNG")
        else:
            im.save(d / n, "GIF")
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-Artist=planted-owner", "-Software=planted-tool",
                    str(d / "fig_xmas_35_real_lens.jpg"), str(d / "fig_wedges_8.png")], check=True)
    return d


@pytest.fixture()
def page(tmp_path, monkeypatch):
    """A synthetic page plus a pin file (PAGE_SHA256_FILE) holding its sha256."""
    p = tmp_path / "page.html"
    p.write_text("<!doctype html><title>t</title><p>a synthetic page</p>\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    pin = tmp_path / "page.sha256"
    pin.write_text(_pin_line(p, PAGE))
    monkeypatch.setenv("PAGE_SHA256_FILE", str(pin))
    return p, sha


# The exact lists, written out: a release that was published must keep its asset names.
FIGS_05 = [f"fig_{n}" for n in """
corner_35_plain_disc.jpg corner_35_real_lens.jpg corner_50_plain_disc.jpg corner_50_real_lens.jpg
diopter_layers_dark.png diopter_layers.png front_vs_back_dark.png front_vs_back.png
hdr_kitchen_hair_none_vs_auto.jpg hdr_kitchen_lamps_none_vs_auto.jpg
journey_35_s1_onaxis_0p7m_focus.png journey_35_s2_onaxis_20m.png journey_35_s3_20m_corner.png
journey_35_s3_20m_midring.png journey_35_s4_around_frame.png journey_35.gif kernels_atlas_35.png kernels_atlas_50.png
layer_weights_dark.png layer_weights.png psf_grid_35.png psf_grid_50.png wedges_8_dark.png wedges_8.png
kitchen_4up.jpg xmas_35_plain_disc.jpg xmas_35_real_lens.jpg xmas_50_plain_disc.jpg xmas_50_real_lens.jpg
xmas_zoom_input_35_50.jpg xmas_zoom_input_disc_35.jpg report054_crop_lens50.png report054_crop_lens35.png
report054_detail_vs_distance.png
""".split()]
FIGS_06 = [f"fig_{n}" for n in """
corner_35_plain_disc.jpg corner_35_real_lens.jpg corner_50_plain_disc.jpg corner_50_real_lens.jpg
diopter_layers_dark.png diopter_layers.png front_vs_back_dark.png front_vs_back.png
hdr_tree_edge_none_vs_auto.jpg hdr_tree_lights_none_vs_auto.jpg
journey_35_s1_onaxis_0p7m_focus.png journey_35_s2_onaxis_20m.png journey_35_s3_20m_corner.png
journey_35_s3_20m_midring.png journey_35_s4_around_frame.png journey_35.gif kernels_atlas_35.png kernels_atlas_50.png
layer_weights_dark.png layer_weights.png psf_grid_35.png psf_grid_50.png wedges_8_dark.png wedges_8.png
tree_4up.jpg tree_lenses_35_50_petzval35.jpg xmas_35_plain_disc.jpg xmas_35_real_lens.jpg xmas_50_plain_disc.jpg xmas_50_real_lens.jpg
xmas_zoom_input_35_50.jpg xmas_zoom_input_disc_35.jpg report054_crop_lens50.png report054_crop_lens35.png
report054_detail_vs_distance.png
""".split()]
# 0.6.1: the 85 mm replaces the 35 mm Petzval in the lens comparison
FIGS_061 = [n.replace("petzval35", "petzval85") for n in FIGS_06]
KITCHEN = ["Demo_input.HEIC", "Demo_portraitmode.HEIC", "Demo_input_before.jpg", "Demo_input_after.jpg",
           "Demo_input_before_edge.jpg", "Demo_input_after_edge.jpg"]
TREE = ["Demo_tree_input.HEIC", "Demo_tree_portraitmode.HEIC", "Demo_tree_input_before.jpg",
        "Demo_tree_input_after.jpg", "Demo_tree_input_before_edge.jpg", "Demo_tree_input_after_edge.jpg"]


def _expected(v: str, photo: list[str], figs: list[str], pages=("isummicron_pipeline.html",), app=()) -> list[str]:
    extras = [*figs, *pages, *app] if figs else []
    return [f"isummicron-{v}-py3-none-any.whl", f"isummicron-{v}.tar.gz", *photo, *extras, "SHA256SUMS"]


@pytest.mark.parametrize("v", ["0.3.0", "0.4.0", "0.4.9"])
def test_asset_list_below_050(v):
    assert rn.assets(v) == _expected(v, KITCHEN, [])


@pytest.mark.parametrize("v", ["0.5.0", "0.5.1", "0.5.2", "0.5.2.1", "0.5.3", "0.5.3.1", "0.5.4", "0.5.4.1", "0.5.5"])
def test_asset_list_05x_is_unchanged(v):
    assert rn.assets(v) == _expected(v, KITCHEN, FIGS_05)


def test_asset_list_060():
    assert rn.assets("0.6.0") == _expected("0.6.0", TREE, FIGS_06, ("isummicron_pipeline.html", "isummicron_layers.html"))


@pytest.mark.parametrize("v", ["0.6.1", "{{VERSION}}"])   # the docs' placeholder is the release being prepared
def test_asset_list_061(v):
    app = [f"BokehLab-{v}-arm64.dmg", f"BokehLab-{v}-sources.zip"]
    assert rn.assets(v) == _expected(v, TREE, FIGS_061, ("isummicron_pipeline.html", "isummicron_layers.html"), app)


@pytest.mark.parametrize("v", ["0.6.1", "{{VERSION}}"])
def test_app_files_are_assets_but_not_figures_or_pages(v):
    for flag in ("--list-figures", "--list-pages"):
        out = subprocess.run([sys.executable, str(REL / "render_notes.py"), flag, v], capture_output=True, text=True)
        assert "BokehLab" not in out.stdout and out.returncode == 0
    out = subprocess.run([sys.executable, str(REL / "render_notes.py"), "--list-app", v], capture_output=True, text=True)
    assert out.stdout.split() == [f"BokehLab-{v}-arm64.dmg", f"BokehLab-{v}-sources.zip"]


@pytest.mark.parametrize("v", ["0.4.9", "0.5.5", "0.6.0", "0.6.0.1", "0.6.1.dev0"])
def test_no_app_files_before_061(v):
    assert rn.app_files(v) == [] and not [n for n in rn.assets(v) if "BokehLab" in n]


def test_asset_list_is_version_gated():
    assert rn.extras("0.4.9") == [] and rn.extras("0.3.0") == []
    out = subprocess.run([sys.executable, str(REL / "render_notes.py"), "--list-figures", "0.4.0"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == ""


def test_stage_strips_and_verifies(tmp_path, figdir, page):
    p, sha = page
    out = tmp_path / "assets"
    r = _run("0.5.0", str(figdir), str(out), "--page", str(p))
    assert r.returncode == 0, r.stderr + r.stdout
    for n in (*rn.FIGURES, PAGE):
        assert (out / n).is_file(), n
    rows = subprocess.run(["exiftool", "-a", "-G1", "-s", str(out / "fig_xmas_35_real_lens.jpg")],
                          capture_output=True, text=True).stdout
    assert "planted" not in rows and "secret-comment" not in rows
    rows = subprocess.run(["exiftool", "-a", "-G1", "-s", str(out / "fig_wedges_8.png")], capture_output=True, text=True).stdout
    assert "planted" not in rows
    txt = (out / "FIGURES.txt").read_text()
    assert txt.startswith("version: 0.5.0\n") and txt.endswith("figure post-checks: all passed\n")
    assert _run("--verify", "0.5.0", str(out)).returncode == 0
    assert (figdir / "fig_xmas_35_real_lens.jpg").read_bytes() != (out / "fig_xmas_35_real_lens.jpg").read_bytes()


def test_verify_refuses_edited_missing_or_dirty(tmp_path, figdir, page):
    p, sha = page
    out = tmp_path / "assets"
    assert _run("0.5.0", str(figdir), str(out), "--page", str(p)).returncode == 0
    # edited after staging
    f = out / "fig_wedges_8.png"
    good = f.read_bytes()
    f.write_bytes(good + b"x")
    r = _run("--verify", "0.5.0", str(out))
    assert r.returncode != 0 and "sha256 not found" in r.stderr
    f.write_bytes(good)
    assert _run("--verify", "0.5.0", str(out)).returncode == 0
    # re-metadata'd but re-hashed file: the metadata rows are still caught
    dirty = out / "fig_xmas_35_real_lens.jpg"
    keep = dirty.read_bytes()
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-Artist=planted-owner", str(dirty)], check=True)
    txt = (out / "FIGURES.txt").read_text().replace(hashlib.sha256(keep).hexdigest(), hashlib.sha256(dirty.read_bytes()).hexdigest())
    (out / "FIGURES.txt").write_text(txt)
    r = _run("--verify", "0.5.0", str(out))
    assert r.returncode != 0 and "metadata rows" in r.stderr
    dirty.write_bytes(keep)
    # missing figure
    (out / "fig_layer_weights.png").unlink()
    r = _run("--verify", "0.5.0", str(out))
    assert r.returncode != 0 and "missing" in r.stderr


def test_page_needs_matching_sha_and_no_sync_markers(tmp_path, figdir, page):
    p, sha = page
    pin = tmp_path / "page.sha256"
    out = tmp_path / "assets"
    pin.write_text("0" * 64 + f"  {PAGE}\n")  # wrong pin: the page must be refused
    r = _run("0.5.0", str(figdir), str(out), "--page", str(p))
    assert r.returncode != 0 and "does not match" in r.stderr
    assert not (out / PAGE).exists()
    marked = tmp_path / "marked.html"
    marked.write_text(p.read_text() + "<!-- sync-after-0.5.0 -->\n")
    pin.write_text(_pin_line(marked, PAGE))  # right sha, bad content
    r = _run("0.5.0", str(figdir), str(out), "--page", str(marked))
    assert r.returncode != 0 and "sync-after" in r.stderr
    for tok in ("IMG_", "S24_"):
        bad = tmp_path / "tok.html"
        bad.write_text(p.read_text() + f"<p>{tok}1234</p>\n")
        pin.write_text(_pin_line(bad, PAGE))
        r = _run("0.5.0", str(figdir), str(out), "--page", str(bad))
        assert r.returncode != 0 and tok in r.stderr
    # no page given: figures stage, the page does not, and verify (hence the publish) refuses
    out2 = tmp_path / "assets2"
    r = _run("0.5.0", str(figdir), str(out2))
    assert r.returncode == 0 and "NOT staged" in r.stderr
    r = _run("--verify", "0.5.0", str(out2))
    assert r.returncode != 0 and PAGE in r.stderr


def test_below_050_stages_nothing(tmp_path, figdir):
    r = _run("0.4.9", str(figdir), str(tmp_path / "a"))
    assert r.returncode != 0 and "0.5.0 and later" in r.stderr
    assert _run("--verify", "0.4.9", str(tmp_path / "a")).returncode == 0


def test_publish_helper_runs_the_verify_step():
    src = (REL / "publish_release.sh").read_text()
    assert 'stage_figures.sh" --verify "$VERSION" "$A"' in src
    assert "--list-figures" in src


def test_pin_file_is_the_reviewed_page_hash_and_verify_rechecks_it(tmp_path, figdir, page):
    real = (REL / "page.sha256").read_text().splitlines()
    assert [ln for ln in real if ln.strip() and not ln.startswith("#")] == [
        f"463c9a2c0ef68b2ca35f651e9c9e9cc4bb2ae183f152cac3b1e5c942c9b1abec  {PAGE}",
        f"297d2c0b8f94ec84c7625bc9f20d0061dec6f0c6fd04ac7c5bc382292ed77ea7  {LAYERS}",
    ]
    p, sha = page
    out = tmp_path / "assets"
    assert _run("0.5.0", str(figdir), str(out), "--page", str(p)).returncode == 0
    assert _run("--verify", "0.5.0", str(out)).returncode == 0
    (tmp_path / "page.sha256").write_text("1" * 64 + f"  {PAGE}\n")  # the pin moved: the staged page no longer matches
    r = _run("--verify", "0.5.0", str(out))
    assert r.returncode != 0 and "page.sha256" in r.stderr


# ---------------------------------------------------------------- 0.6.0: two pages that link to each other
def test_page_list_by_version():
    assert rn.pages("0.4.9") == []
    assert rn.pages("0.5.0") == rn.pages("0.5.5") == [PAGE]
    assert rn.pages("0.6.0") == rn.pages("{{VERSION}}") == [PAGE, LAYERS]
    r = subprocess.run([sys.executable, str(REL / "render_notes.py"), "--list-pages", "0.6.0"],
                       capture_output=True, text=True)
    assert r.stdout.split() == [PAGE, LAYERS]


@pytest.fixture()
def two(tmp_path, monkeypatch):
    """0.6.0 figures, two synthetic pages linking to each other, and a pin file with one line per page."""
    figs = tmp_path / "figs06"
    figs.mkdir()
    for i, n in enumerate(x for x in rn.extras("0.6.0") if x not in (PAGE, LAYERS)):
        fmt = {"jpg": "JPEG", "png": "PNG", "gif": "GIF"}[n.rsplit(".", 1)[1]]
        PIL.new("RGB", (8, 6), (5 * i, 200 - 4 * i, 90)).save(figs / n, fmt)
    pin = tmp_path / "page.sha256"
    monkeypatch.setenv("PAGE_SHA256_FILE", str(pin))

    class Two:
        out = tmp_path / "assets"
        a, b = tmp_path / "a.html", tmp_path / "b.html"

        def write(self, body_a=f'<a href="{LAYERS}#top">layers</a>', body_b=f'<a href="./{PAGE}">back</a>',
                  lines=None):
            self.a.write_text(f'<!doctype html><title>a</title><a href="#x">x</a>{body_a}\n')
            self.b.write_text(f"<!doctype html><title>b</title>{body_b}\n")
            pin.write_text("".join(lines) if lines is not None
                           else _pin_line(self.a, PAGE) + _pin_line(self.b, LAYERS))

        def stage(self, *pages):
            args = pages or ("--page", str(self.a), "--layers-page", str(self.b))
            return _run("0.6.0", str(figs), str(self.out), *args)

        def verify(self):
            return _run("--verify", "0.6.0", str(self.out))

    t = Two()
    t.write()
    return t


def test_two_pages_stage_and_verify(two):
    r = two.stage()
    assert r.returncode == 0, r.stderr + r.stdout
    assert (two.out / PAGE).read_bytes() == two.a.read_bytes()
    assert (two.out / LAYERS).read_bytes() == two.b.read_bytes()
    assert two.verify().returncode == 0, two.verify().stderr


@pytest.mark.parametrize("flag,missing", [("--page", LAYERS), ("--layers-page", PAGE)])
def test_a_missing_page_stops_the_release(two, flag, missing):
    r = two.stage(flag, str(two.a if flag == "--page" else two.b))
    assert r.returncode == 0 and f"{missing} NOT staged" in r.stderr, r.stderr
    r = two.verify()
    assert r.returncode != 0 and missing in r.stderr


def test_wrong_or_absent_pin_is_refused(two):
    good_a = _pin_line(two.a, PAGE)
    for lines, why in (([good_a], LAYERS),                                             # no line
                       ([good_a, "0" * 64 + f"  {LAYERS}\n"], "does not match"),       # wrong sum
                       ([good_a, _pin_line(two.b, LAYERS), _pin_line(two.b, LAYERS)], LAYERS),  # two lines
                       ([good_a, _pin_line(two.b, PAGE)], PAGE)):                       # under the wrong name
        two.write(lines=lines)
        r = two.stage()
        assert r.returncode != 0 and why in r.stderr, (lines, r.stderr)
        assert not (two.out / PAGE).exists() and not (two.out / LAYERS).exists()


def test_verify_refuses_a_changed_or_removed_second_page(two):
    assert two.stage().returncode == 0
    (two.out / LAYERS).write_text("<p>edited</p>\n")
    r = two.verify()
    assert r.returncode != 0 and LAYERS in r.stderr
    (two.out / LAYERS).unlink()
    r = two.verify()
    assert r.returncode != 0 and LAYERS in r.stderr


@pytest.mark.parametrize("body", [
    '<a href="isummicron_other.html">x</a>', "<a href='sub/isummicron_layers.html'>x</a>",
    '<a href="/isummicron_layers.html">x</a>', '<a href="index.html">x</a>', '<img src="photo.jpg">'])
def test_a_link_to_something_not_staged_is_refused(two, body):
    for kw in ({"body_a": body}, {"body_b": body}):
        two.write(**kw)
        r = two.stage()
        assert r.returncode != 0 and "not a released page" in r.stderr, (kw, r.stderr)
        assert not (two.out / PAGE).exists()


def test_links_that_are_fine(two):
    two.write(body_a='<a href="#s">s</a><a href="https://github.com/chuang44-tiff/iSummicron">e</a><img src="data:image/png;base64,AA">'
                     f'<a href="{LAYERS}?v=1#s">l</a><script>var s = \'<a href="nowhere.html">\';</script>')
    r = two.stage()
    assert r.returncode == 0, r.stderr


def test_second_page_gets_the_same_content_checks(two):
    for tok in ("IMG_", "S24_", "sync-after", "TODO" + "060"):
        two.write(body_b=f"<p>{tok}1</p>")
        r = two.stage()
        assert r.returncode != 0, tok
        assert not (two.out / LAYERS).exists()


def test_older_release_has_one_page_only(tmp_path, figdir, page, two):
    p, _ = page   # fixtures share PAGE_SHA256_FILE; rewrite it for this page
    (tmp_path / "page.sha256").write_text(_pin_line(p, PAGE))
    r = _run("0.5.0", str(figdir), str(tmp_path / "old"), "--page", str(p), "--layers-page", str(two.b))
    assert r.returncode != 0 and "one page" in r.stderr, r.stderr
