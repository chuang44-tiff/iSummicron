"""The packaged app's entry point: the memory limit it sets. Skipped in a tree without scripts/app."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from summicron.gui import _core
from summicron.render import convolve

ENTRY = Path(__file__).resolve().parents[2] / "scripts" / "app" / "app_entry.py"
if not ENTRY.is_file():
    pytest.skip("scripts/app/app_entry.py is not in this tree", allow_module_level=True)
GIB = 1024**3


def _entry():
    spec = importlib.util.spec_from_file_location("app_entry", ENTRY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cap_constant_is_the_renderers():
    assert _entry().RENDER_CAP_BYTES == convolve.MAX_BYTES


@pytest.mark.parametrize("ram,want", [(8, int(8 * GIB * 0.6)), (16, int(16 * GIB * 0.6)), (24, convolve.MAX_BYTES),
                                      (128, convolve.MAX_BYTES)])
def test_cap_follows_physical_memory(monkeypatch, ram, want):
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", "0")   # so monkeypatch restores the variable afterwards
    monkeypatch.delenv("ISUMMICRON_MAX_BYTES")
    _entry().set_memory_cap(ram * GIB)
    assert convolve._budget_bytes() == want


def test_an_already_set_cap_wins(monkeypatch):
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", "123456789")
    _entry().set_memory_cap(8 * GIB)
    assert convolve._budget_bytes() == 123456789


def test_simulated_memory_is_read_only_by_the_self_test(monkeypatch):
    mod = _entry()
    monkeypatch.setenv(mod.SIM_RAM_VAR, "8")
    assert mod.physical_memory(["app", "--self-test"]) == 8 * GIB
    assert mod.physical_memory(["app"]) != 8 * GIB or _core.physical_memory_bytes() == 8 * GIB
