"""s39b items 2 and 6: the shipped-lens registry contract.

Parametrised over ``LENS_ARTIFACTS`` with no literal key list and no count:
adding a lens must not require editing this file, and a half-added lens
(missing pin, stray file, v1 tensor, untracked file, no help text) goes red.
Spec: doc/plan/phase2/section39_lens-registry/locked-spec-s39b-final.md.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from summicron.psf_model import ray_kernel
from summicron.render import _artifacts as art
from summicron.render import convolve
from tests.fixtures import registry_checks as rc

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "summicron" / "_artifacts"
KEYS = list(art.LENS_ARTIFACTS)


def test_tables_same_keys():
    assert rc.check_tables(art.LENS_ARTIFACTS, art.KERNELS_SHA256,
                           art.KERNELS_FRONT_SHA256) == []


def test_default_consistent():
    assert rc.check_default(art.LENS_ARTIFACTS, art.DEFAULT_LENS, art._ARTIFACT_NAME) == []


@pytest.mark.parametrize("key", KEYS)
def test_key_rule(key):
    assert rc.check_key(key) == []


def test_name_prefix_unique():
    assert rc.check_names(art.LENS_ARTIFACTS) == []


@pytest.fixture(scope="module")
def _problems():
    """One load per lens, shared by the file-level tests below."""
    out = {}
    for key in KEYS:
        out[key] = rc.check_file(
            key, art.default_tensor_path(key),
            art.KERNELS_SHA256.get(key), art.KERNELS_FRONT_SHA256.get(key),
            convolve.load_tensor, ray_kernel.validate_v2,
            convolve._npz_facts, convolve._check_tensor_scale)
    return out


@pytest.mark.parametrize("key", KEYS)
def test_schema2_and_pins(key, _problems):
    bad = [p for p in _problems[key] if "box" not in p and "scale" not in p]
    assert bad == []


@pytest.mark.parametrize("key", KEYS)
def test_boxes_le_255(key, _problems):
    assert [p for p in _problems[key] if "box" in p] == []


@pytest.mark.parametrize("key", KEYS)
def test_scale_facts(key, _problems):
    assert [p for p in _problems[key] if "scale" in p] == []


def test_dir_equals_registry():
    assert rc.check_dir(art.LENS_ARTIFACTS, ART_DIR) == []


def test_git_tracked():
    res = rc.check_tracked(art.LENS_ARTIFACTS, ART_DIR)
    if res is None:
        pytest.skip("not a git checkout")
    assert res == []


# ---- item 6 (U-6): help coverage; these go red on a pure add, by design (M3)
def _lens_help() -> str:
    p = convolve.build_parser()
    return next(a for a in p._actions if "--lens" in a.option_strings).help


@pytest.mark.parametrize("key", KEYS)
def test_help_covers_keys(key):
    assert f"{key} = " in _lens_help(), (
        f"add `{key} = ...` to the --lens help in summicron/render/_render_args.py (M3)")


@pytest.mark.parametrize("key", KEYS)
def test_descriptions_cover_keys(key):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "gen_cli_reference", ROOT / "scripts" / "gen_cli_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert f"`{key}`" in mod.DESCRIPTIONS["lens"], (
        f"add `{key}` to gen_cli_reference.DESCRIPTIONS['lens'] and regenerate "
        "release/public-overlay/docs/cli-reference.md (M3)")
