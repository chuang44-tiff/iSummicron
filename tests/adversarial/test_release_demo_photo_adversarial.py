"""The release demo photo and the unfilled-number gate (dev-only; skipped in the public tree).

strip_assets.sh runs for real on SYNTHETIC photos with synthetic metadata, in a scratch repo, against a
stub stage (no renderer). No real photo is read.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
if not (REL / "demo_photo.py").is_file():
    pytest.skip("scripts/release is not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
import demo_photo as dp  # noqa: E402
import privacy_gate as pg  # noqa: E402
import render_notes as rn  # noqa: E402

MARK = "TODO" + "060"   # assembled: tests/ ships, and the gate scans every shipped file

# ------------------------------------------------------------- names
def test_old_releases_keep_the_kitchen_names():
    for v in ("0.4.9", "0.5.0", "0.5.5", "0.5.9.1"):
        a = rn.assets(v)
        assert "Demo_input.HEIC" in a and "Demo_input_after_edge.jpg" in a
        assert not [n for n in a if "tree" in n], v
    assert "fig_kitchen_4up.jpg" in rn.assets("0.5.5")


@pytest.mark.parametrize(("v", "petzval"), [("0.6.0", "35"), ("0.6.0.1", "35"), ("0.6.1", "85"), ("1.0.0", "85"),
                                            ("{{VERSION}}", "85")])
def test_new_releases_carry_the_tree_names(v, petzval):
    a = rn.assets(v)
    for n in ("Demo_tree_input.HEIC", "Demo_tree_portraitmode.HEIC", "Demo_tree_input_before.jpg",
              "Demo_tree_input_after_edge.jpg", "fig_tree_4up.jpg", "fig_hdr_tree_lights_none_vs_auto.jpg",
              "fig_hdr_tree_edge_none_vs_auto.jpg", f"fig_tree_lenses_35_50_petzval{petzval}.jpg"):
        assert n in a, n
    assert not [n for n in a if "kitchen" in n or n.startswith(("Demo_input", "Demo_portrait"))]
    assert len(a) == len(set(a))
    assert not [n for n in a if "IMG" in n]


def _clear_of_centre_lines(x0, y0, x1, y1, w, h) -> bool:
    """No horizontal, vertical or 45 degree line through the frame centre crosses the box."""
    cx, cy = w / 2, h / 2
    pts = [(x - cx, y - cy) for x in (x0, x1) for y in (y0, y1)]
    return all(min(f(x, y) for x, y in pts) >= 0 or max(f(x, y) for x, y in pts) <= 0
               for f in (lambda x, y: x, lambda x, y: y, lambda x, y: x - y, lambda x, y: x + y))


def test_tree_crops_stay_between_the_centre_lines():
    x, y, cw, ch = dp.TREE_LENS_CROP
    assert _clear_of_centre_lines(x, y, x + cw, y + ch, 4284, 5712)
    for box in (dp.TREE.edge_crop, *dp.TREE_HDR_CROPS.values()):
        assert _clear_of_centre_lines(*box, 1536, 2048), box


# ------------------------------------------------------------- unfilled numbers
def _fails(text: str) -> list[str]:
    rep = pg.Report()
    pg.scan_text(rep, "x.md", text, [])
    return [f for f in rep.fails if "P11" in f]


def test_unfilled_marker_refused_in_text():
    assert _fails(f"ok\nIt takes {MARK}(seconds) to render.\n")
    assert not _fails("A TODO list and todo 060 are not the marker.\n")


@pytest.mark.parametrize("rel", ["docs/speed.md", "summicron/x.py", "summicron/gui/web/x.js"])
def test_unfilled_marker_fails_the_tree_gate(tmp_path, rel):
    f = tmp_path / rel
    f.parent.mkdir(parents=True)
    f.write_text(f"# {MARK}(n)\n")
    rep, _ = pg.check_tree(tmp_path, [], wheel=False)
    assert [x for x in rep.fails if "P11" in x and rel in x], rep.fails


def test_unfilled_marker_fails_the_notes_and_commit_message_gate(tmp_path):
    p = tmp_path / "notes.md"
    p.write_text(f"Faster by {MARK}(factor).\n")
    rep = pg.Report()
    pg.check_commit_msg(rep, p, [])
    assert [x for x in rep.fails if "P11" in x]


# ------------------------------------------------------------- strip_assets.sh
STUB = {
    "summicron/__init__.py": "",
    "summicron/depth/__init__.py": "",
    "summicron/depth/estimate.py": "def extract_lidar_depth(p):\n    return None\n",
    "summicron/io/__init__.py": "",
    "summicron/io/hdr_load_macos.py": (
        "import numpy as np, pillow_heif\nfrom PIL import Image\npillow_heif.register_heif_opener()\n"
        "def load_hdr_heic(p):\n    return np.asarray(Image.open(p).convert('RGB'))\n"),
    "summicron/render/__init__.py": "",
    "summicron/render/api.py": (
        "from summicron.io.hdr_load_macos import load_hdr_heic\n"
        "class RenderOptions:\n"
        "    @classmethod\n"
        "    def canonical_bench(cls, path, focus, return_linear=False, out_path=None):\n"
        "        o = cls(); o.path, o.out = path, out_path; return o\n"
        "def render_image(o):\n"
        "    a = load_hdr_heic(o.path); o.out.write_bytes(a.tobytes())\n"
        "    class R: output_u8 = a; output_linear = a\n"
        "    return R()\n"),
}
# what recipe S must remove, and what it keeps (so only check (i) can stop it)
STRIPPED_TAGS = ["-GPSLatitude=1", "-GPSLatitudeRef=N", "-Make=SynthCam", "-Model=SynthModel", "-Software=9.9",
                 "-DateTimeOriginal=2026:01:01 00:00:00", "-CreateDate=2026:01:01 00:00:00", "-LensModel=SynthLens",
                 "-XMP-dc:Creator=someone"]


def _photo(path: Path, tags: list[str]) -> None:
    import pillow_heif
    from PIL import Image

    pillow_heif.register_heif_opener()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (120, 90, 60)).save(path, "HEIF", quality=90)
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-n", "-Orientation=1", *tags, str(path)], check=True)


def _run_strip(tmp: Path, tags: list[str], recipe_off: bool = False) -> tuple[subprocess.CompletedProcess, Path]:
    if not (shutil.which("exiftool") and shutil.which("conda") and sys.platform == "darwin"):
        pytest.skip("needs macOS, exiftool and conda")
    repo = tmp / "repo"
    repo.mkdir()
    for src in dp.TREE.sources:
        _photo(repo / src, tags)
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t" + "@" + "users.noreply.github.com"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *args], check=True)
    sha = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    w = tmp / "rel" / sha[:12]
    (w / "tree.sha").parent.mkdir(parents=True)
    (w / "tree.sha").write_text("0" * 40 + "\n")
    for rel, body in STUB.items():
        f = w / "stage-test" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(body)
    tool = REL
    if recipe_off:   # a broken recipe that removes nothing: the post-check alone must refuse
        tool = tmp / "tool"
        shutil.copytree(REL, tool, ignore=shutil.ignore_patterns("__pycache__"))
        sh = tool / "strip_assets.sh"
        txt = sh.read_text()
        start = txt.index("  exiftool -q -overwrite_original -gps:all=")
        sh.write_text(txt[:start] + "  :\n" + txt[txt.index("\n}\n", start):])
    out = tmp / "out"
    r = subprocess.run(["bash", str(tool / "strip_assets.sh"), "HEAD", str(out)], cwd=repo, capture_output=True,
                       text=True, env=dict(os.environ, RELEASE_ROOT=str(tmp / "rel")), timeout=300)
    return r, out


def _tags(f: Path) -> str:
    return subprocess.run(["exiftool", "-a", "-G1", "-s", str(f)], capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("tags", [STRIPPED_TAGS, []], ids=["full-metadata", "nothing-to-remove"])
def test_strip_writes_clean_tree_assets(tmp_path, tags):
    r, out = _run_strip(tmp_path, tags)
    assert r.returncode == 0, r.stdout + r.stderr
    for name in dp.TREE.heics:
        rows = _tags(out / name)
        for bad in ("GPS", "SynthCam", "SynthModel", "SynthLens", "2026:01:01", "someone"):
            assert bad not in rows, (name, bad)
        assert name in (out / "MANIFEST.txt").read_text()
    assert "post-checks (i)-(v): all passed" in (out / "MANIFEST.txt").read_text()


@pytest.mark.parametrize("tag", ["-SerialNumber=X123", "-OwnerName=Someone"])
def test_strip_refuses_data_the_recipe_does_not_remove(tmp_path, tag):
    r, out = _run_strip(tmp_path, [tag])
    assert r.returncode == 1 and "FAIL (i)" in r.stdout, r.stdout + r.stderr
    assert not list(out.glob("*"))


def test_strip_post_check_refuses_gps_left_behind(tmp_path):
    r, out = _run_strip(tmp_path, ["-GPSLatitude=1", "-GPSLatitudeRef=N"], recipe_off=True)
    assert r.returncode == 1 and "FAIL (i)" in r.stdout and "GPS" in r.stdout, r.stdout + r.stderr
    assert not list(out.glob("*"))


# ------------------------------------------------------------- figure script (stubbed renders)
def test_tree_figure_script_writes_its_release_figures(tmp_path, monkeypatch):
    """No render: the CLI is stubbed; names, crop sizes and the empty metadata are checked."""
    import make_figs060_render as m
    from PIL import Image

    calls = []

    def fake(work, tag, *extra):
        calls.append((tag, extra))
        return Image.new("RGB", m.AT2048 if "--downres" in extra else m.FULL)

    monkeypatch.setattr(m, "cli_render", fake)
    monkeypatch.setattr(m, "PHOTO", dp.TREE._replace(src_input="in.png", src_portrait="ip.png"))
    monkeypatch.setattr(m, "ROOT", tmp_path)
    for n in ("in.png", "ip.png"):
        Image.new("RGB", (428, 571)).save(tmp_path / n)
    out = tmp_path / "out"
    m.main(out)
    made = {p.name for p in out.glob("*.jpg")}
    assert made == {n for n in rn.extras("0.6.1") if "tree" in n}
    assert Image.open(out / "fig_tree_lenses_35_50_petzval85.jpg").width == 3 * 740 + 2 * 8
    assert [t for t, _ in calls] == ["k35", "k50", "k35_none", "k85"]
