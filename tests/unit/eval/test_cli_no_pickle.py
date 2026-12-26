"""``isummicron eval`` never unpickles a fixture file."""
import json

import numpy as np
import pytest

from summicron.cli import main as cli_main
from summicron.eval.__main__ import _load_fixture

_RGB = np.zeros((4, 4, 3), dtype=np.float32)
_DEPTH = np.ones((4, 4), dtype=np.float32)


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (open, (self.marker, "w"))


def _npz(tmp_path, **extra):
    path = tmp_path / "f.npz"
    np.savez(path, rgb=_RGB, depth_m=_DEPTH, **extra)
    return path


def test_pickled_annotation_is_refused_without_running_it(tmp_path, capsys):
    marker = tmp_path / "ran"
    path = _npz(tmp_path, annotation=np.array(_Payload(str(marker)), dtype=object))
    code = cli_main(["eval", "--input", str(path), "--rendered", str(path),
                     "--output", str(tmp_path / "r.json")])
    err = capsys.readouterr().err.strip()
    assert not marker.exists()
    assert code == 2
    assert err.startswith("eval: ") and "pickled" in err and "\n" not in err


@pytest.mark.parametrize("encode", [str, str.encode], ids=["str", "bytes"])
def test_json_string_annotation(tmp_path, encode):
    path = _npz(tmp_path, annotation=np.array(encode(json.dumps({"scene": "x"}))))
    assert _load_fixture(path)[2] == {"scene": "x"}
