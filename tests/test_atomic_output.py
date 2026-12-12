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


@pytest.mark.parametrize("case", ["symlink", "hardlink", "write_failure"])
def test_export_reference_png_replaces_the_file_only_on_success(tmp_path, monkeypatch, case):
    import cv2
    from inksweep import cli

    raw = tmp_path / "ink/hecate/raw/reading/d+00.tif"
    values = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
    io.write_tif(raw, values)
    original = raw.read_bytes()
    dest = tmp_path / "refs"
    args = ["export-reference", str(tmp_path), str(dest), "--name", "seg", "--readers", "hecate", "--depths=0"]
    dest.mkdir()
    png = dest / "seg__hecate__L66zc32.50_reverse.png"
    if case == "write_failure":
        png.write_bytes(b"previous")

        def fail_write(path, image):
            Path(path).write_bytes(b"partial")
            return False

        with monkeypatch.context() as patch:
            patch.setattr(cv2, "imwrite", fail_write)
            with pytest.raises(OSError):
                cli.main(args)
        assert png.read_bytes() == b"previous"
        assert list(dest.iterdir()) == [png]
    elif case == "symlink":
        png.symlink_to(raw)
    else:
        png.hardlink_to(raw)

    assert cli.main(args) == 0
    assert raw.read_bytes() == original
    assert not png.is_symlink()
    assert list(dest.iterdir()) == [png]
    ok, expected = cv2.imencode(".png", np.arange(256, dtype=np.uint8).reshape(16, 16))
    assert ok and png.read_bytes() == expected.tobytes()
