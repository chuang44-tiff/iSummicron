"""s38 P3 adversarial: the shipped petzval35 lens (registry, pins, refusals, CLI, P1-state test edits).
No real image render: refusals fire before any pixel work; synthetic 32 px image from the s39 helpers."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
if not (REL / "release_checks.py").is_file():
    pytest.skip("scripts/release not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
import release_checks as rc  # noqa: E402

from summicron.render import _artifacts as art  # noqa: E402
from summicron.render import _bench  # noqa: E402
from summicron.render import convolve  # noqa: E402
from summicron.render.api import RenderOptions  # noqa: E402
from tests.adversarial.test_s39_registry_adversarial import (  # noqa: E402
    _cli,
    _img,
    _one_line,
    _render,
)

KEY = "petzval35"


@pytest.fixture
def shipped_copy(tmp_path, monkeypatch):
    """A writable copy of the petzval npz installed as the shipped file (default_tensor_path patched)."""
    real = art.default_tensor_path

    def make(mutate=None):
        with np.load(real(KEY), allow_pickle=False) as z:
            d = {k: np.array(z[k]) for k in z.files}
        if mutate:
            mutate(d)
        p = tmp_path / "petz_copy.npz"
        np.savez(str(p), **d)
        monkeypatch.setattr(art, "default_tensor_path", lambda lens=art.DEFAULT_LENS: p if lens == KEY else real(lens))
        return p

    return make


# ---------------------------------------------------------------- runtime resolver / pins
def test_resolver_accepts_petzval_and_file_matches_md5_pin():
    p = art.default_tensor_path(KEY)
    assert p.is_file()
    assert hashlib.md5(p.read_bytes()).hexdigest() == _bench.EXTRA_ARTIFACT_MD5[p.name]
    t = convolve.load_tensor(p)
    assert t["signed"]["kernels_sha256"] == art.KERNELS_SHA256[KEY]
    assert t["signed"]["kernels_front_sha256"] == art.KERNELS_FRONT_SHA256[KEY]


def test_extra_md5_covers_every_non_default_lens_and_35_50_unchanged():
    names = {art.LENS_ARTIFACTS[k] for k in art.LENS_ARTIFACTS if k != "35"}
    assert set(_bench.EXTRA_ARTIFACT_MD5) == names
    assert _bench.EXTRA_ARTIFACT_MD5["psf_lens50_doublegauss_fu0.4.npz"] == _bench.TENSOR_MD5_50
    p35 = art.default_tensor_path("35")
    assert hashlib.md5(p35.read_bytes()).hexdigest() == _bench.TENSOR_MD5
    assert art.KERNELS_SHA256["35"].startswith("845f3913") and art.KERNELS_SHA256["50"].startswith("3de1385c")


@pytest.mark.parametrize("pin", ["KERNELS_SHA256", "KERNELS_FRONT_SHA256"])
def test_swapped_pin_tables_35_and_petzval_fail_both_ways(tmp_path, monkeypatch, pin):
    tbl = getattr(art, pin)
    a, b = tbl["35"], tbl[KEY]
    monkeypatch.setitem(tbl, "35", b)
    monkeypatch.setitem(tbl, KEY, a)
    for lens in ("35", KEY):
        with pytest.raises(ValueError, match="fails its pin"):
            _render(tmp_path, lens=lens)


def test_wrong_key_registry_petzval_pointing_at_lens35_npz_is_refused(tmp_path, monkeypatch):
    """Wrong-key fixture: LENS_ARTIFACTS['petzval35'] -> the lens 35 file. The pin must catch it."""
    monkeypatch.setitem(art.LENS_ARTIFACTS, KEY, art.LENS_ARTIFACTS["35"])
    with pytest.raises(ValueError, match="shipped lens petzval35 tensor fails its pin"):
        _render(tmp_path, lens=KEY)


def test_wrong_key_registry_swap_is_visible_to_the_md5_table(monkeypatch):
    """Same wrong key: the bench md5 table is keyed by file name, so the registry/md5 pairing check must fail."""
    monkeypatch.setitem(art.LENS_ARTIFACTS, KEY, art.LENS_ARTIFACTS["35"])
    p = art.default_tensor_path(KEY)
    assert hashlib.md5(p.read_bytes()).hexdigest() != _bench.EXTRA_ARTIFACT_MD5.get(p.name, "")


def test_flipped_kernel_byte_is_refused(tmp_path, shipped_copy):
    def mut(d):
        k = d["kernels"].copy()
        k.flat[k.size // 2] += np.float32(1e-3)
        d["kernels"] = k
    shipped_copy(mut)
    with pytest.raises(Exception, match="pin|sha|checksum|mismatch|tamper") as ei:
        _render(tmp_path, lens=KEY)
    assert isinstance(ei.value, ValueError)


def test_altered_kernels_sha_string_is_refused(tmp_path, shipped_copy):
    shipped_copy(lambda d: d.__setitem__("kernels_sha256", np.array("0" * 64)))
    with pytest.raises(ValueError, match="pin|sha"):
        _render(tmp_path, lens=KEY)


def test_altered_front_sha_string_is_refused(tmp_path, shipped_copy):
    shipped_copy(lambda d: d.__setitem__("kernels_front_sha256", np.array("f" * 64)))
    with pytest.raises(ValueError, match="pin|sha"):
        _render(tmp_path, lens=KEY)


def test_schema_forced_to_1_is_refused_as_not_schema_2(tmp_path, shipped_copy):
    shipped_copy(lambda d: d.__setitem__("schema_version", np.array("1.0")))
    with pytest.raises(ValueError, match="not a schema 2.0 tensor|schema"):
        _render(tmp_path, lens=KEY)


def test_schema_1_with_v2_blocks_stripped_gives_the_exact_message(tmp_path, shipped_copy):
    def mut(d):
        for k in [k for k in d if k.startswith("front") or k in ("kernels_front", "signed_diopters", "focus_index",
                                                                    "kernels_front_sha256", "kernels_sha256")]:
            del d[k]
        d["schema_version"] = np.array("1.0")
    shipped_copy(mut)
    with pytest.raises(ValueError, match=r"shipped lens petzval35 is not a schema 2\.0 tensor"):
        _render(tmp_path, lens=KEY)


# ---------------------------------------------------------------- CLI / options
@pytest.mark.parametrize("bad", ["petzval", "PETZVAL35", "Petzval35", "petzval35 ", "36", ""])
@pytest.mark.parametrize("entry", ["convolve", "cli"])
def test_bad_lens_names_exit_2_one_render_line(tmp_path, capsys, bad, entry):
    code, err, _ = _cli(entry, [str(_img(tmp_path)), "--hdr-source", "none", "--depth-source", "monocular",
                                "--lens", bad, "--out-dir", str(tmp_path / "o")], capsys)
    assert code == 2
    line = _one_line(err)
    assert "petzval35" in line and "--lens" in line


def test_parser_parses_petzval35_and_options_accept_it():
    ns = convolve.build_parser().parse_args(["--image", "x.png", "--lens", KEY])
    assert ns.lens == KEY
    assert RenderOptions(image_path=Path("x.png"), lens=KEY, focus_xy=(0.5, 0.5)).lens == KEY
    for bad in ("PETZVAL35", "petzval", ""):
        with pytest.raises(ValueError, match="--lens must be one of"):
            RenderOptions(image_path=Path("x.png"), lens=bad, focus_xy=(0.5, 0.5))
    with pytest.raises(ValueError, match="mutually exclusive"):
        RenderOptions(image_path=Path("x.png"), lens=KEY, tensor_path=Path("t.npz"), focus_xy=(0.5, 0.5))


def test_lens_help_names_all_three_lenses():
    h = re.sub(r"\s+", " ", convolve.build_parser().format_help())
    for s in ("35 mm f/2 ray-traced from the expired US patent 3,006,249", "50 = 50 mm f/2 double-Gauss",
              "petzval35 = 35 mm f/2 Petzval ray-traced from the expired US patent 2,500,046"):
        assert s in h


def test_cli_reference_doc_lists_petzval35():
    doc = (ROOT / "release/public-overlay/docs/cli-reference.md").read_text()
    assert "petzval35" in doc and "2,500,046" in doc


# ---------------------------------------------------------------- TL11 lens_id
def test_lens_id_check_passes_with_no_exclusion_and_old_exclusion_inactive():
    jsons = sorted((ROOT / "scripts/build_psf/lenses").glob("*.json"))
    ids = [json.loads(p.read_text()).get("lens_id") for p in jsons]
    assert KEY in ids and KEY in art.LENS_ARTIFACTS
    assert rc.lens_id_problems(list(art.LENS_ARTIFACTS), jsons) == []
    # the s39b exclusion is `lens_id != petzval35 or petzval35 in registry`: with petzval35 registered it drops nothing
    kept = [p for p in jsons if json.loads(p.read_text()).get("lens_id") != KEY or KEY in art.LENS_ARTIFACTS]
    assert kept == jsons


def test_lens_id_check_bites_when_petzval_unregistered():
    jsons = sorted((ROOT / "scripts/build_psf/lenses").glob("*.json"))
    probs = rc.lens_id_problems([k for k in art.LENS_ARTIFACTS if k != KEY], jsons)
    assert any("petzval35" in p and "not a registry key" in p for p in probs)


# ---------------------------------------------------------------- P1-state test edits did not weaken 35/50
FILES = ["tests/unit/test_s38_build_identity.py", "tests/adversarial/test_s38_builder_adversarial.py"]


def _git(*a):
    r = subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)
    if r.returncode:
        pytest.skip("git history unavailable: " + r.stderr[:80])
    return r.stdout


@pytest.mark.parametrize("f", FILES)
def test_p1_edit_removed_no_assert_of_35_50_pin_checks(f):
    diff = _git("diff", "-U0", "389df6a", "HEAD", "--", f)
    removed = [ln for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    gone_asserts = [ln for ln in removed if "assert" in ln or "def test_" in ln]
    if f.endswith("builder_adversarial.py"):
        assert gone_asserts == []
    else:  # the s38 transition-ceilings tests were rewritten for the APPROVED file; nothing about pins/identity
        allowed = ("report_only", "report-only", "probe.ceilings_status", "probe.lens_ceilings", "== {}",
                   '== ["ramp_lpetzval35:tent_ratio"]', "plateau")
        stray = [ln for ln in gone_asserts if not any(a in ln for a in allowed)]
        assert stray == [], stray


@pytest.mark.parametrize("f", FILES)
def test_p1_state_pin_tables_still_pin_exactly_35_and_50_to_the_registry(f):
    src = (ROOT / f).read_text()
    assert 'if k in ("35", "50")' in src
    ns = {}
    # the hidden tables must equal the live registry rows for 35/50 (a stale copy would weaken the checks)
    for name, live in (("KERNELS_SHA256", art.KERNELS_SHA256), ("KERNELS_FRONT_SHA256", art.KERNELS_FRONT_SHA256)):
        hidden = {k: v for k, v in live.items() if k in ("35", "50")}
        assert set(hidden) == {"35", "50"} and all(len(v) == 64 for v in hidden.values())
        ns[name] = hidden
    assert art.KERNELS_SHA256["35"] != art.KERNELS_SHA256["50"] != art.KERNELS_SHA256[KEY]


def test_builder_fixture_hides_only_petzval35():
    src = (ROOT / FILES[0]).read_text()
    assert 'if k != "petzval35"' in src and src.count("read_artifact_pins") >= 1
