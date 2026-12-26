"""A lens that used to ship is refused with one line that names its replacement."""
from __future__ import annotations

from pathlib import Path

import pytest
from _s36_helpers import make_bridge

from summicron.gui import bridge
from summicron.render import _artifacts as art
from summicron.render.api import RenderOptions
from tests.adversarial.test_s39_registry_adversarial import _cli

REMOVED = sorted(art.REMOVED_LENSES)


def _line(old):
    return (f"--lens {old} was removed; use {art.REMOVED_LENSES[old]}, or pass the {old} "
            "tensor file from an older release with --tensor")


def test_the_table_names_only_gone_lenses_and_live_replacements():
    assert REMOVED
    assert not set(REMOVED) & set(art.LENS_ARTIFACTS)
    assert set(art.REMOVED_LENSES.values()) <= set(art.LENS_ARTIFACTS)


@pytest.mark.parametrize("old", REMOVED)
def test_python_api_raises_value_error(old):
    for call in (lambda: art.default_tensor_path(old),
                 lambda: RenderOptions(image_path=Path("x.png"), lens=old, focus_xy=(0.5, 0.5))):
        with pytest.raises(ValueError) as e:
            call()
        assert str(e.value) == _line(old)


@pytest.mark.parametrize("old", REMOVED)
@pytest.mark.parametrize("entry", ["convolve", "cli"])
@pytest.mark.parametrize("extra", [[], ["--tensor", "t.npz"]], ids=["alone", "with-tensor"])
def test_cli_exits_2_with_one_line(capsys, entry, old, extra):
    code, err, _ = _cli(entry, ["x.png", "--lens", old, *extra], capsys)
    assert code == 2 and err == f"render: {_line(old)}\n"


@pytest.mark.parametrize("old", REMOVED)
def test_bokeh_lab_refuses_the_id_and_does_not_list_it(tmp_path, old):
    b, image_id = make_bridge(tmp_path)
    try:
        assert old not in [r["id"] for r in b.listLenses()]
        out = b.startPreview({"imageId": image_id, "lensId": old, "focusXY": [0.5, 0.5]})
        assert out == bridge.BAD_INPUT, out
    finally:
        b._close()
