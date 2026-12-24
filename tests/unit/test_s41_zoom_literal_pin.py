"""s41: every 0.95 zoom-switch literal in the render path is a strict ``pix_scale < 0.95``,
and the set of sites is the declared one (the guard's ``ZOOM_BELOW`` must mirror them)."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from summicron.render import _scale_guard

ROOT = Path(__file__).resolve().parents[2]
FILES = ("summicron/render/convolve.py", "summicron/render/_front.py", "summicron/gui/_core.py")
# (file, enclosing function) -> number of literals; matched by function, not by line number
DECLARED = Counter({
    ("summicron/render/convolve.py", "_build_basis_kernel"): 3,
    ("summicron/render/convolve.py", "render"): 4,
    ("summicron/render/_front.py", "_front_plan"): 1,
    ("summicron/gui/_core.py", "_scaled_side"): 1,
})


def _sites(rel):
    tree = ast.parse((ROOT / rel).read_text())
    out = []

    def walk(node, fn, parent):
        for ch in ast.iter_child_nodes(node):
            f = ch.name if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn is None else fn
            if isinstance(ch, ast.Constant) and isinstance(ch.value, float) and ch.value == 0.95:
                out.append((f, node))
            walk(ch, f, node)

    walk(tree, None, None)
    return out


def test_zoom_below_mirrors_literal():
    assert _scale_guard.ZOOM_BELOW == 0.95


def test_every_095_is_strict_less_than_pix_scale_and_sites_are_declared():
    found = Counter()
    for rel in FILES:
        for fn, parent in _sites(rel):
            assert isinstance(parent, ast.Compare), (rel, fn, "0.95 outside a comparison")
            assert len(parent.ops) == 1 and isinstance(parent.ops[0], ast.Lt), (rel, fn)
            left = parent.left
            assert isinstance(left, ast.Name) and left.id in ("pix_scale", "ps"), (rel, fn)
            found[(rel, fn)] += 1
    assert found == DECLARED
