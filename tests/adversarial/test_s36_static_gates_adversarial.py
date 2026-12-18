"""Static gates: no images in git (section 6.4), the Phase W hard entry gate (section 2, W), temp hygiene."""
from __future__ import annotations

import ast
import glob
import subprocess
import tempfile

import pytest
from _s36_adv import REPO, make_bridge

GUI = REPO / "summicron" / "gui"
IMG_EXT = (".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".tif", ".tiff", ".gif", ".bmp", ".npz", ".npy",
           ".exr", ".dng")
PATHS = ["runs", "summicron/gui", "scripts/s36", "tests/fixtures"]


def _git(*args):
    try:
        subprocess.check_output(["git", "rev-parse", "--is-inside-work-tree"], cwd=REPO, stderr=subprocess.DEVNULL)
        return subprocess.check_output(["git", *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")


def _bad(listing):
    out = []
    for p in listing.splitlines():
        if not p.lower().endswith(IMG_EXT):
            continue
        if p.startswith(("runs/", "summicron/gui/", "scripts/s36/")) or p.startswith("tests/fixtures/s36"):
            out.append(p)
    return out


def test_no_images_or_arrays_tracked():
    assert not _bad(_git("ls-files", "--", *PATHS))


def test_no_images_or_arrays_would_be_added_by_git_add():
    # every s36 file is still untracked, so ls-files alone is vacuous: check what `git add -A` would pick up
    assert not _bad(_git("ls-files", "--others", "--exclude-standard", "--", *PATHS))


def test_runs_mock_assets_are_ignored():
    _git("rev-parse", "--is-inside-work-tree")
    r = subprocess.run(["git", "check-ignore", "-q", "--no-index", "runs/s36_mock/manifest.json"], cwd=REPO)
    assert r.returncode == 0, "runs/s36_mock must be gitignored"


# --------------------------------------------------------------------------- hard entry gate


def _py_files():
    return sorted(GUI.rglob("*.py"))


def test_realbridge_exists_and_the_page_never_names_it():
    """Phase W: the entry gate is passed (RULINGS 2026-12-01); RealBridge lives in bridge.py only."""
    homes = []
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ClassDef) and node.name == "RealBridge":
                homes.append(p.name)
    assert homes == ["bridge.py"], homes
    assert "RealBridge" not in "".join(p.read_text() for p in GUI.rglob("*.js"))


def test_no_gui_code_calls_render_image_or_render():
    calls = []
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name in ("render_image", "render", "run_cli_render") and p.name != "worker.py":
                    calls.append(f"{p.name}:{node.lineno}")
    assert not calls, calls


def test_render_image_import_only_inside_core_pinned_callables():
    """``_core.pinned_callables`` imports render_image by design (signature pin); nowhere else may."""
    hits = []
    for p in _py_files():
        tree = ast.parse(p.read_text())
        parents = {}
        for node in ast.walk(tree):
            for ch in ast.iter_child_nodes(node):
                parents[ch] = node
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = {a.name for a in node.names}
                mod = getattr(node, "module", "") or ""
                if names & {"render_image", "render", "run_cli_render"} or mod.endswith(("render.api",)) \
                        or "summicron.render.convolve" in names:
                    fn = node
                    while fn in parents and not isinstance(fn, ast.FunctionDef):
                        fn = parents[fn]
                    where = fn.name if isinstance(fn, ast.FunctionDef) else "<module>"
                    hits.append((p.name, where))
    assert [h for h in hits if h[0] != "worker.py"] == [("_core.py", "pinned_callables")], hits
    assert {h[1] for h in hits if h[0] == "worker.py"} <= {"render_job"}, hits  # the child job only


def test_only_core_imports_render_or_depth_and_only_main_imports_webview():
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text())):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            for m in mods:
                if m.startswith(("summicron.render", "summicron.depth")):
                    assert p.name in ("_core.py", "worker.py"), (p.name, m)
                if m.split(".")[0] == "webview":
                    assert p.name == "__main__.py", (p.name, m)


def test_no_subprocess_or_eval_of_page_input_in_bridge():
    src = (GUI / "bridge.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("eval", "exec"), node.lineno
    # the only subprocess call is the list-form `open -R` reveal (no shell)
    assert "shell=True" not in src


# --------------------------------------------------------------------------- temp hygiene


def test_close_removes_the_bridge_temp_dir(tmp_path):
    before = set(glob.glob(f"{tempfile.gettempdir()}/bokehlab-*"))
    b, _ = make_bridge(tmp_path)
    tmp = b._tmp
    assert str(tmp) not in before
    b._close()
    b._worker.join(timeout=5)
    assert not tmp.exists()


def test_memory_retry_fires_once_per_action():
    import re
    js = (REPO / "summicron" / "gui" / "web" / "app.js").read_text()
    m = re.search(r'k === "memory" && evt\.suggestionPx[^\n]*', js)
    assert m and "!run.retried" in m.group(0)
    assert "S.run.retried = true" in js
