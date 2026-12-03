import json
from pathlib import Path

import numpy as np
import pytest

from inksweep import io


@pytest.mark.parametrize("format", ["tif", "png", "json"])
@pytest.mark.parametrize("failure", ["write", "replace"])
def test_atomic_output_failure(tmp_path, monkeypatch, format, failure):
    image = np.arange(12, dtype=np.uint8).reshape(3, 4)
    path = tmp_path / f"output.{format}"
    path.write_bytes(b"previous output")
    writer, value = {
        "tif": (io.write_tif, image),
        "png": (io.write_png, image),
        "json": (io.write_json, {"maps": 1}),
    }[format]

    def fail_replace(source, destination):
        assert source.stat().st_size > 0
        raise OSError("replace failed")

    def fail_write(temp, *args, **kwargs):
        with Path(temp).open("wb") as stream:
            stream.write(b"partial")
        if format == "png":
            return False
        raise OSError("write failed")

    with monkeypatch.context() as patch:
        if failure == "replace":
            patch.setattr(io.os, "replace", fail_replace)
        elif format == "tif":
            patch.setattr("tifffile.imwrite", fail_write)
        elif format == "png":
            patch.setattr("cv2.imwrite", fail_write)
        else:
            patch.setattr(Path, "write_text", fail_write)

        message = {"write": "write failed", "replace": "replace failed"}[failure]
        if format == "png" and failure == "write":
            message = "could not write"
        with pytest.raises(OSError, match=message):
            writer(path, value)

    assert path.read_bytes() == b"previous output"
    assert list(tmp_path.iterdir()) == [path]

    assert writer(path, value) == path
    if format == "tif":
        np.testing.assert_array_equal(io.read_tif(path), value)
    elif format == "png":
        import cv2

        np.testing.assert_array_equal(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), value)
    else:
        assert json.loads(path.read_text()) == value
    assert list(tmp_path.iterdir()) == [path]
