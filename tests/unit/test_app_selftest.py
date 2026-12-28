"""The packaged app's checks: the self-test's pass/fail decision and the bundle checks. Skipped without scripts/app."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "scripts" / "app"
if not (APP / "selftest.py").is_file():
    pytest.skip("scripts/app is not in this tree", allow_module_level=True)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, APP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


selftest = _load("selftest")
checks = _load("bundle_checks")


def _good() -> dict:
    run = {"type": "done", "engine": "gpu", "engineReason": None}
    return {"web": {"/": "200 OK"},
            "runs": {"preview_35": dict(run), "export_35": dict(run), "after_cancel": dict(run)},
            "forced_cpu": {"type": "done", "engine": "tiled", "engineReason": "forced"},
            "gpu_vs_cpu": {"same_shape": True, "max_diff": 2, "differing": 10},
            "cancel": {"type": "cancelled", "engine": "gpu"}}


def test_gpu_run_passes():
    assert selftest.failures(_good(), "gpu") == []


def test_silent_cpu_fallback_fails():
    res = _good()
    res["runs"]["export_35"] = {"type": "done", "engine": "tiled", "engineReason": None}
    assert len(selftest.failures(res, "gpu")) == 1


def test_gpu_engine_with_a_reason_fails():
    res = _good()
    res["runs"]["preview_35"]["engineReason"] = "gpu-error"
    assert len(selftest.failures(res, "gpu")) == 1


@pytest.mark.parametrize("engine,reason", [("gpu", None), ("tiled", "memory")])
@pytest.mark.parametrize("expect", ["gpu", "any"])
def test_forced_run_on_the_wrong_engine_fails(expect, engine, reason):
    res = _good()
    res["forced_cpu"].update(engine=engine, engineReason=reason)
    assert len(selftest.failures(res, expect)) == 1


@pytest.mark.parametrize("diff", [{"same_shape": True, "max_diff": 3, "differing": 1}, {"same_shape": False}])
def test_image_difference_fails(diff):
    res = _good()
    res["gpu_vs_cpu"] = diff
    assert len(selftest.failures(res, "any")) == 1


def test_cancel_on_the_wrong_engine_fails():
    res = _good()
    res["cancel"]["engine"] = "tiled"
    assert len(selftest.failures(res, "gpu")) == 1


def test_any_accepts_a_memory_fallback():
    res = _good()
    for r in res["runs"].values():
        r.update(engine="tiled", engineReason="memory")
    res["cancel"]["engine"] = "tiled"
    assert selftest.failures(res, "any") == []


def test_a_refused_size_passes_only_with_its_retry():
    res = _good()
    res["runs"]["export_50"] = {"type": "error"}
    assert selftest.failures(res, "gpu")
    res["runs"]["export_50_retry"] = copy.copy(res["runs"]["export_35"])
    assert selftest.failures(res, "gpu") == []


@pytest.mark.parametrize("missing", ["web", "runs", "forced_cpu", "gpu_vs_cpu", "cancel"])
def test_a_partial_result_fails(missing):
    res = _good()
    del res[missing]
    assert selftest.failures(res, "any")


def test_minimum_macos_above_the_target_fails():
    assert checks.check_minos({"a": "11.0", "b": "14.0.0"}, "14.0") is None
    assert "needs macOS 14.2" in checks.check_minos({"a": "11.0", "b": "14.2"}, "14.0")


def _fake_app(root: Path) -> Path:
    """The layout PyInstaller makes: the library in Frameworks, the metallib in Resources, links between them."""
    fw, rs = root / "Contents" / "Frameworks", root / "Contents" / "Resources"
    for d in (fw / "mlx" / "lib", rs / "mlx" / "lib"):
        d.mkdir(parents=True)
    (fw / "mlx" / "lib" / "libmlx.dylib").write_bytes(b"lib")
    (rs / "mlx" / "lib" / "mlx.metallib").write_bytes(b"metal")
    (fw / "mlx" / "lib" / "mlx.metallib").symlink_to("../../../Resources/mlx/lib/mlx.metallib")
    (fw / "libmlx.dylib").symlink_to("mlx/lib/libmlx.dylib")
    (fw / "mlx.metallib").symlink_to("mlx/lib/mlx.metallib")
    return root


def test_mlx_files_in_place(tmp_path):
    assert checks.check_mlx(_fake_app(tmp_path)) is None


def test_missing_metallib_fails(tmp_path):
    app = _fake_app(tmp_path)
    (app / "Contents" / "Resources" / "mlx" / "lib" / "mlx.metallib").unlink()
    assert "found 0" in checks.check_mlx(app)


def test_duplicate_metallib_fails(tmp_path):
    app = _fake_app(tmp_path)
    (app / "Contents" / "Frameworks" / "mlx.metallib").unlink()
    (app / "Contents" / "Frameworks" / "mlx.metallib").write_bytes(b"metal")
    assert "found 2" in checks.check_mlx(app)


def test_library_link_without_a_metallib_beside_it_fails(tmp_path):
    app = _fake_app(tmp_path)
    (app / "Contents" / "Frameworks" / "mlx.metallib").unlink()
    assert "not beside" in checks.check_mlx(app)
