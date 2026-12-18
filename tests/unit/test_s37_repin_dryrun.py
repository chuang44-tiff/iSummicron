"""s37 D0: the pure helpers of scripts/s37/repin_dryrun.py (self-contained, no renders, no runs/ files)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "s37" / "repin_dryrun.py"

if not SCRIPT.is_file():
    pytest.skip("scripts/s37 absent (release tree)", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("repin_dryrun_under_test", SCRIPT)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


# ---------------------------------------------------------------- junit classifier

JUNIT = """<?xml version="1.0"?><testsuites><testsuite>
<testcase classname="t.a" name="ok"/>
<testcase classname="t.a" name="bad"><failure message="boom">x</failure></testcase>
<testcase classname="t.a" name="err"><error message="setup">x</error></testcase>
<testcase classname="t.a" name="skp"><skipped type="pytest.skip" message="why"/></testcase>
<testcase classname="t.a" name="xf"><skipped type="pytest.xfail" message="reason"/></testcase>
</testsuite></testsuites>"""


def test_parse_junit_statuses(tmp_path):
    p = tmp_path / "j.xml"
    p.write_text(JUNIT)
    got = R.parse_junit(p)
    assert got["t.a::ok"][0] == "passed"
    assert got["t.a::bad"] == ("failed", "boom")
    assert got["t.a::err"][0] == "failed"
    assert got["t.a::skp"] == ("skipped", "why")
    assert got["t.a::xf"][0] == "xfailed"


def test_classify_changes_kinds():
    control = {"a": ("passed", ""), "b": ("passed", ""), "c": ("xfailed", "r"), "d": ("passed", ""),
               "gone": ("passed", ""), "same": ("passed", ""), "s": ("skipped", "m")}
    flip = {"a": ("failed", "boom"), "b": ("skipped", "x"), "c": ("passed", ""), "d": ("passed", ""),
            "new": ("passed", ""), "same": ("passed", ""), "s": ("passed", "")}
    rows = {r["id"]: r["kind"] for r in R.classify_changes(control, flip)}
    assert rows == {"a": "pass->fail", "b": "pass->skip", "c": "xfail->XPASS", "gone": "removed",
                    "new": "new", "s": "skip->pass"}
    assert "same" not in rows and "d" not in rows


def test_parse_summary_line():
    txt = "noise\n1 failed, 4239 passed, 247 skipped, 41 xfailed, 1 xpassed, 3 warnings in 1200.00s (0:20:00)\n"
    c = R.parse_summary_line(txt)
    assert (c["failed"], c["passed"], c["skipped"], c["xfailed"], c["xpassed"]) == (1, 4239, 247, 41, 1)
    assert R.parse_summary_line("nothing here")["passed"] == 0


# ---------------------------------------------------------------- patch allowlist

def test_patch_paths_accepts_the_edit_set():
    assert R.patch_paths_problems(sorted(R.EDIT_SET)) == []
    assert R.patch_paths_problems(sorted(R.EDIT_SET) + ["tests/unit/test_s05_defaults.py"],
                                  ["tests/unit/test_s05_defaults.py"]) == []


@pytest.mark.parametrize("bad", [
    "summicron/_artifacts/psf_lens35_us3006249_fu0.4.npz",
    "runs/x/anything.npz",
    "scripts/release/privacy_gate.py",
    "release/public-overlay/runs/vibe_bench/README.md",
    "scripts/s35/_s35common.py",
    "scripts/s37/gate_exact.py",
    "doc/plan/phase2/section37_back-retrace-054/golden-manifest.json",
    "tests/fixtures/defocus.py",
    "../iSummicron-s36/app.py",
    "summicron/render/convolve.py",          # a protected path outside the section 1 edit set
    "CHANGELOG.md",
])
def test_patch_paths_rejects(bad):
    assert R.patch_paths_problems([bad]), bad


def test_patch_class_a_must_be_a_test():
    assert R.patch_paths_problems(["summicron/render/convolve.py"], ["summicron/render/convolve.py"])


# ---------------------------------------------------------------- tensor copy checker

def _good(lens):
    a = R.ACCEPTED[lens]
    return a["md5"], a["sha256"], a["size"]


def test_tensor_copy_accepts_accepted_bytes():
    for lens in ("35", "50"):
        R.check_tensor_bytes(lens, *_good(lens))


def test_tensor_copy_rejects_spike_md5s():
    for md5 in R.SPIKE_MD5:
        with pytest.raises(R.PhaseError, match="spike"):
            R.check_tensor_bytes("35", md5, R.ACCEPTED["35"]["sha256"], R.ACCEPTED["35"]["size"])


def test_tensor_copy_rejects_same_kernels_different_file():
    # a re-saved file keeps the kernel arrays (same kernel sha) but changes the bytes
    md5, sha, size = _good("35")
    with pytest.raises(R.PhaseError):
        R.check_tensor_bytes("35", "0" * 32, sha, size)
    with pytest.raises(R.PhaseError):
        R.check_tensor_bytes("35", md5, "0" * 64, size)
    with pytest.raises(R.PhaseError):
        R.check_tensor_bytes("35", md5, sha, size + 1)
    with pytest.raises(R.PhaseError):          # the other lens's bytes
        R.check_tensor_bytes("35", *_good("50"))


def test_digests_of_a_file(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert R.file_digests(f) == ("900150983cd24fb0d6963f7d28e17f72",
                                 "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", 3)


# ---------------------------------------------------------------- eye mapper, defaults, load gate, __file__

def test_eye_options_mapper_drops_and_keeps():
    rec = {"image_path": "Demo_input.HEIC", "tensor_path": "psf_lens35.npz", "lens": None, "focus_xy": [0.4, 0.39],
           "downres": 2048, "front_focus": True, "engine": "reference", "back_blend": "tent",
           "box_parity": "odd", "depth_source": "lidar", "out_path": None, "out_dir": None, "hdr_source": "macos"}
    got = R.map_eye_options(rec, "35", "iphoneImage/Demo_input.HEIC")
    for k in ("tensor_path", "back_blend", "box_parity"):
        assert k not in got
    assert got["lens"] == "35" and got["image_path"] == "iphoneImage/Demo_input.HEIC"
    for k, v in rec.items():
        if k not in ("tensor_path", "back_blend", "box_parity", "lens", "image_path"):
            assert got[k] == v, k


def test_defaults_checker():
    assert R.check_defaults("tent", "odd", "legacy", "legacy") == []
    assert R.check_defaults("tent", "legacy", "legacy", "legacy")        # only one switch flipped
    assert R.check_defaults("legacy", "odd", "legacy", "legacy")
    assert R.check_defaults("tent", "odd", "tent", "legacy")             # render() must stay legacy
    assert R.check_defaults("tent", "odd", "legacy", "odd")
    assert R.check_defaults("legacy", "legacy", "legacy", "legacy")      # nothing flipped


def test_load_gate():
    assert R.load_gate(20.0) and R.load_gate(3.2)
    assert not R.load_gate(20.01) and not R.load_gate(231.0)


def test_exact_file_assertion():
    root = "/x/branch"
    R.check_summicron_file("/x/branch/summicron/__init__.py", root)
    with pytest.raises(R.PhaseError):          # a prefix match is not enough
        R.check_summicron_file("/x/branch/runs/s37/x/summicron/__init__.py", root)
    with pytest.raises(R.PhaseError):
        R.check_summicron_file("/x/branch2/summicron/__init__.py", root)


def test_set_pin_text_exactly_one_match():
    t = 'A = "%s"\nB = "%s"\n' % ("a" * 32, "b" * 32)
    assert R.set_pin_text(t, "A", "c" * 32) == 'A = "%s"\nB = "%s"\n' % ("c" * 32, "b" * 32)
    with pytest.raises(R.PhaseError):
        R.set_pin_text(t, "Z", "c" * 32)
    with pytest.raises(R.PhaseError):
        R.set_pin_text(t + t, "A", "c" * 32)


def test_patch_paths_from_text_reads_the_patch_not_a_tree():
    text = ("diff --git a/a/b.py b/a/b.py\nindex 1..2 100644\n--- a/a/b.py\n+++ b/a/b.py\n@@ -1 +1 @@\n-x\n+y\n"
            "diff --git a/c.md b/c.md\n--- a/c.md\n+++ b/c.md\n@@ -1 +1 @@\n-x\n+y\n")
    assert R.patch_paths_from_text(text) == ["a/b.py", "c.md"]
    assert R.patch_paths_from_text("") == []


def _d(path, body):
    return f"diff --git a/{path} b/{path}\nindex 1..2 100644\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-x\n+{body}\n"


def test_patch_delta_equal_and_r16_review_and_unexpected():
    patch = _d("a.py", "y") + _d("b.py", "y")
    assert R.patch_delta(patch, patch, [])["ok"]
    # an R16-named path differs: ok, but handed to the Team Lead
    land = _d("a.py", "y") + _d("b.py", "z")
    d = R.patch_delta(land, patch, ["b.py"])
    assert d["ok"] and d["review_by_team_lead"] == ["b.py"] and not d["unexpected"]
    # the same difference on a path that is not named: a STOP
    d = R.patch_delta(land, patch, [])
    assert not d["ok"] and d["unexpected"] == ["b.py"]
    # a path only in the landed diff (R16 file outside the patch) needs naming; a missing patch path is unexpected
    d = R.patch_delta(_d("a.py", "y") + _d("c.py", "q"), patch, ["c.py"])
    assert d["review_by_team_lead"] == ["c.py"] and d["unexpected"] == ["b.py"]
    # index and hunk header lines never count
    assert R.patch_delta(patch.replace("index 1..2", "index 9..8").replace("@@ -1 +1 @@", "@@ -5 +5 @@"), patch, [])["ok"]

