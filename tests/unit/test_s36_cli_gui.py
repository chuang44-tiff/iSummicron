"""s36 Phase X: the ``isummicron gui`` subcommand, the ``gui`` extra and the page in the wheel."""
from __future__ import annotations

import subprocess
import sys
import tomllib
import types
import zipfile
from pathlib import Path

import pytest

from summicron import cli

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "summicron" / "gui" / "web"


def test_gui_listed_in_help(capsys):
    with pytest.raises(SystemExit) as ei:
        cli.main(["--help"])
    assert ei.value.code == 0
    out = capsys.readouterr().out
    assert "gui" in out and "desktop app" in out


def test_gui_help_text_has_no_brand(capsys):
    with pytest.raises(SystemExit):
        cli.main(["gui", "--help"])
    out = capsys.readouterr().out
    assert "desktop app" in out
    for word in ("leica", "leitz", "bokeh lab"):
        assert word not in out.lower()


def test_gui_missing_pywebview_one_line_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", None)  # makes `import webview` raise ImportError
    rc = cli.main(["gui"])
    assert rc == 2
    err = capsys.readouterr().err
    assert err == "gui: pywebview is not installed; pip install 'isummicron[gui]'\n"


def test_gui_off_macos_one_line_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["gui"]) == 2
    assert capsys.readouterr().err == "gui: the desktop app needs macOS on Apple silicon\n"


def _stub_gui(monkeypatch, fn):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    import summicron.gui.__main__ as gui_main

    monkeypatch.setattr(gui_main, "main", fn)


def test_gui_debug_is_forwarded(monkeypatch):
    seen = []
    _stub_gui(monkeypatch, lambda argv=None: seen.append(argv) or 0)
    assert cli.main(["gui", "--debug"]) == 0
    assert seen == [["--real", "--debug"]]


def _boom(exc):
    def fn(argv=None):
        raise exc
    return fn


def test_gui_error_contract_one_line(monkeypatch, capsys):
    monkeypatch.delenv("ISUMMICRON_DEBUG", raising=False)
    _stub_gui(monkeypatch, _boom(RuntimeError("no window")))
    assert cli.main(["gui"]) == 2
    assert capsys.readouterr().err == "gui: no window\n"


@pytest.mark.parametrize("exc", [NotImplementedError("x"), RecursionError("x")])
def test_gui_programming_errors_propagate(monkeypatch, exc):
    monkeypatch.delenv("ISUMMICRON_DEBUG", raising=False)
    _stub_gui(monkeypatch, _boom(exc))
    with pytest.raises(type(exc)):
        cli.main(["gui"])


def test_gui_debug_env_reraises(monkeypatch):
    monkeypatch.setenv("ISUMMICRON_DEBUG", "1")
    _stub_gui(monkeypatch, _boom(RuntimeError("no window")))
    with pytest.raises(RuntimeError):
        cli.main(["gui"])


def test_gui_runs_real_bridge(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    import summicron.gui.__main__ as gui_main

    seen = []
    monkeypatch.setattr(gui_main, "main", lambda argv=None: seen.append(argv) or 0)
    assert cli.main(["gui"]) == 0
    assert seen == [["--real"]]


@pytest.mark.parametrize("argv", [["--help"], ["render", "--help"], ["gui", "--help"], ["eval", "--help"]])
def test_other_paths_do_not_import_gui(argv):
    code = (
        "import sys\n"
        "from summicron import cli\n"
        "try:\n"
        f"    cli.main({argv!r})\n"
        "except SystemExit:\n"
        "    pass\n"
        "bad = sorted(m for m in sys.modules if m == 'webview' or m.startswith('webview.')"
        " or m == 'summicron.gui' or m.startswith('summicron.gui.'))\n"
        "print('LOADED', bad, file=sys.stderr)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert "LOADED []" in r.stderr, r.stderr[-2000:]


def test_gui_extra_pins_pywebview():
    proj = tomllib.loads((REPO / "pyproject.toml").read_text())
    gui = proj["project"]["optional-dependencies"]["gui"]
    assert any(d.startswith("pywebview==") for d in gui), gui
    assert "isummicron[heic,hdr-macos]" in gui, gui  # reuse the extras, no hand-copied lines
    assert not any(d.startswith(("pillow-heif", "pyobjc")) for d in gui), gui


def test_pyproject_ships_web_dir():
    """The page ships through ``packages = ["summicron"]``: nothing excludes or re-adds summicron/gui/web."""
    wheel = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "summicron" in wheel["packages"]
    assert "only-include" not in wheel
    for pat in wheel.get("exclude", []):
        assert "gui" not in pat and "web" not in pat, pat
    assert not [k for k in wheel.get("force-include", {}) if "gui" in k]  # a duplicate path breaks the build
    files = [p for p in WEB.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert {p.name for p in files} >= {"index.html", "app.js", "app.css", "strings.js"}
    if not (REPO / ".git").exists():
        pytest.skip("no git metadata (staged release tree)")
    rel = [str(p.relative_to(REPO)) for p in files]
    ignored = subprocess.run(["git", "check-ignore", *rel], cwd=REPO, capture_output=True, text=True).stdout.split()
    assert not ignored, ignored


@pytest.mark.slow
def test_wheel_contains_every_web_file(tmp_path):
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(tmp_path), str(REPO)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        pytest.skip(f"wheel build unavailable here: {r.stderr[-300:]}")
    (whl,) = tmp_path.glob("*.whl")
    names = set(zipfile.ZipFile(whl).namelist())
    want = {str(p.relative_to(REPO)) for p in WEB.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert want and want <= names, sorted(want - names)
