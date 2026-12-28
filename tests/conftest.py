"""Root conftest: refuse to run against a stray/shadowing `summicron` (HYG-0 item 9)."""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent

def pytest_configure(config):
    import summicron
    f = getattr(summicron, "__file__", None)  # None => namespace fragment (stray site-packages dir)
    if f is None or Path(f).resolve().parent != _REPO_ROOT / "summicron":
        pytest.exit(f"summicron imported from {f!r}, not under repo root {_REPO_ROOT}", returncode=4)


@pytest.fixture(autouse=True)
def _clear_memory_budget_env(monkeypatch):
    """R-native-mem 9c: the memory guard reads one piece of external state,
    ``ISUMMICRON_MAX_BYTES``. Clear it so a developer's shell never changes a
    test outcome (CI determinism)."""
    monkeypatch.delenv("ISUMMICRON_MAX_BYTES", raising=False)


@pytest.fixture(scope="session")
def g1_render(tmp_path_factory):
    """The canonical bench render (lens 35, exact engine), made once per session
    and shared by the slow tests that only need its result. It must match the
    pinned md5. ``out`` is the saved JPEG, ``result`` the render result with
    ``output_linear`` and diagnostics. Tests whose subject is the route (the
    command line, the console script) render for themselves."""
    from summicron.render._bench import G1_FOCUS_XY, G1_IMAGE, G1_MD5

    image = _REPO_ROOT / G1_IMAGE
    if sys.platform != "darwin" or not image.exists():
        pytest.skip("needs macOS and the bench image")
    from summicron.render.api import RenderOptions, render_image

    out = tmp_path_factory.mktemp("g1") / "g1.jpg"
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ISUMMICRON_MAX_BYTES", raising=False)
        opts = RenderOptions.canonical_bench(image, G1_FOCUS_XY, out_path=out, return_linear=True)
        result = render_image(opts, on_progress=lambda m: None)
    assert hashlib.md5(out.read_bytes()).hexdigest() == G1_MD5
    return SimpleNamespace(out=out, result=result)
