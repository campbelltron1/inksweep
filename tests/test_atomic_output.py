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
    args = ["export-reference", str(tmp_path), str(dest), "--name", "seg", "--readers", "hecate",
            "--depths=0", "--orientations=reverse"]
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


@pytest.mark.parametrize("reader", ["dnative", "hecate"])
@pytest.mark.parametrize("failure", ["quantise", "encode", "directory"])
def test_export_reference_stages_all_maps_before_replacing_any(tmp_path, monkeypatch, reader, failure):
    import cv2
    import tifffile
    from inksweep import compare

    dest = tmp_path / "refs"
    args = (tmp_path, dest, "seg", [reader], [0, 1])
    raw = tmp_path / "ink" / reader / "raw"
    for side in ("reading", "blind"):
        io.write_tif(raw / side / "d+00.tif", np.ones((4, 5), np.float32))
    # Only the reverse reference exists from an earlier export. Both +1 inputs are missing.
    assert compare.export_reference(*args, orientations=["reverse"]) == 1
    (previous,) = dest.iterdir()
    previous.write_bytes(b"previous")

    def fail_second(path, image, **kwargs):
        if image[0, 0] == 0:
            Path(path).write_bytes(b"partial")
            if reader == "hecate":
                return False
            raise OSError("encoder failed")
        return encode(path, image, **kwargs)

    def fail_quantise(image, storage):
        if image[0, 0] == 0:
            raise ValueError("quantisation failed")
        return quantise(image, storage)

    io.write_tif(raw / "blind/d+00.tif", np.zeros((4, 5), np.float32))
    second = dest / compare.reference_name("seg", reader, "forward", 0)
    if failure == "directory":
        second.mkdir()
    with monkeypatch.context() as patch:
        if failure == "quantise":
            quantise = compare.quantise
            patch.setattr(compare, "quantise", fail_quantise)
        elif failure == "encode":
            codec = cv2 if reader == "hecate" else tifffile
            encode = codec.imwrite
            patch.setattr(codec, "imwrite", fail_second)
        with pytest.raises(ValueError if failure == "quantise" else OSError):
            compare.export_reference(*args)
    if failure == "directory":
        second.rmdir()
    assert list(dest.iterdir()) == [previous]
    assert previous.read_bytes() == b"previous"

    assert compare.export_reference(*args) == 2
    assert len(list(dest.iterdir())) == 2
    for orientation, expected in (("reverse", 255), ("forward", 0)):
        path = dest / compare.reference_name("seg", reader, orientation, 0)
        np.testing.assert_array_equal(compare.read_reference(path), np.full((4, 5), expected, np.uint8))


@pytest.mark.parametrize("case", ["direct", "chain", "dangling", "external", "hardlink"])
def test_export_reference_preserves_linked_raw_inputs(tmp_path, case):
    from inksweep import compare

    raw = tmp_path / "ink/dnative/raw"
    values = np.full((4, 5), 0.5, np.float32)
    io.write_tif(raw / "reading/d+00.tif", values)
    other = raw / "blind/d+00.tif"
    other.parent.mkdir()
    dest = tmp_path / "refs"
    target = dest / compare.reference_name("seg", "dnative", "reverse", 0)
    external = io.write_tif(tmp_path / "external.tif", values)
    dest.mkdir()
    if case == "chain":
        target.symlink_to(external)
    elif case != "dangling":
        io.write_tif(target, values)
    if case == "hardlink":
        other.hardlink_to(target)
    else:
        other.symlink_to(external if case == "external" else target)

    args = (tmp_path, dest, "seg", ["dnative"], [0])
    if case in ("direct", "chain", "dangling"):
        with pytest.raises(ValueError, match="raw map"):
            compare.export_reference(*args)
        assert list(dest.iterdir()) == ([] if case == "dangling" else [target])
        assert target.is_symlink() == (case == "chain")
    else:
        assert compare.export_reference(*args) == 2
    if case == "dangling":
        assert other.is_symlink() and not other.exists()
    else:
        assert other.read_bytes() == external.read_bytes()


@pytest.mark.parametrize("kind", ["marker", "map", "manifest", "stats", "valid", "ensemble"])
@pytest.mark.parametrize("link", ["input", "output", "hardlink"])
def test_export_reference_preserves_sweep_files(tmp_path, kind, link):
    from inksweep import compare, ensemble

    out, dest = tmp_path / "out", tmp_path / "refs"
    pixels = np.eye(4, dtype=np.float32)
    for side in ("reading", "blind"):
        io.write_tif(out / f"ink/test/raw/{side}/d+00.tif", pixels)
    source = {
        "marker": io.write_json(io.receipt_path(out, "test", "reading", 0), {"depth": 0}),
        "map": io.write_tif(ensemble.map_file(out, "test", "reading", 0), pixels),
        "manifest": io.write_json(out / "ink.json", {"schema": "inksweep/ink/1"}),
        "stats": io.write_json(out / "ink/stats.json", {"valid_px": 4}),
        "valid": io.write_tif(out / "ink/valid.tif", pixels.astype(np.uint8)),
        "ensemble": io.write_tif(out / "ink/ensemble.tif", pixels),
    }[kind]
    before = source.read_bytes()
    dest.mkdir()
    target = dest / compare.reference_name("seg", "test", "forward", 0)
    args = out, dest, "seg", ["test"], [0]
    if link == "input":
        source.rename(target)
        source.symlink_to(target)
        with pytest.raises(ValueError, match="reference export"):
            compare.export_reference(*args)
        assert list(dest.iterdir()) == [target]  # No earlier reverse export either.
    else:
        if link == "output":
            target.symlink_to(source)
        else:
            target.hardlink_to(source)
        assert compare.export_reference(*args) == 2
        assert not target.samefile(source)
    assert source.read_bytes() == before


@pytest.mark.parametrize("side", ["reading", "blind"])
@pytest.mark.parametrize("dangling", [False, True])
def test_export_reference_preserves_ensemble_depths(tmp_path, side, dangling):
    from inksweep import compare, ensemble

    out, dest = tmp_path / "out", tmp_path / "refs"
    pixels = np.eye(4, dtype=np.float32)
    for d in (0, 1):
        io.write_tif(out / f"ink/test/raw/reading/d{d:+03d}.tif", pixels)
    # Even a reading-only export can replace the blind ensemble at a different depth.
    source = ensemble.map_file(out, "ensemble", side, 0)
    source.parent.mkdir(parents=True)
    target = dest / compare.reference_name("seg", "test", "reverse", 1)
    if not dangling:
        io.write_tif(target, pixels)
    source.symlink_to(target)

    with pytest.raises(ValueError, match="ensemble"):
        compare.export_reference(out, dest, "seg", ["test"], [0, 1], orientations=["reverse"])
    assert list(dest.iterdir()) == ([] if dangling else [target])
    assert source.is_symlink()
    if not dangling:
        np.testing.assert_array_equal(io.read_tif(source), pixels)


@pytest.mark.parametrize("image", [
    "preview_d-01.png", "grey/other__ct__d-01.png", "grey/other__hecate_blind__d-01.png",
    "grey/other__ensemble__d-01.png",
])
@pytest.mark.parametrize("dangling", [False, True])
def test_export_reference_preserves_linked_image(tmp_path, image, dangling):
    from inksweep import compare

    out, dest = tmp_path / "out", tmp_path / "refs"
    for d in (-1, 0):
        io.write_tif(out / f"ink/hecate/raw/blind/d{d:+03d}.tif", np.eye(4, dtype=np.float32))
    # The last reference can replace an image at another selected depth.
    source = out / "ink" / image
    source.parent.mkdir(exist_ok=True)
    target = dest / compare.reference_name("seg", "hecate", "forward", 0)
    if not dangling:
        io.write_png(target, np.zeros((4, 4, 3), dtype=np.uint8))
        before = target.read_bytes()
    source.symlink_to(target)

    with pytest.raises(ValueError, match=source.stem):
        compare.export_reference(out, dest, "seg", ["hecate"], [-1, 0], orientations=["forward"])
    assert list(dest.iterdir()) == ([] if dangling else [target])
    assert source.is_symlink()
    if not dangling:
        assert source.read_bytes() == before


def test_export_reference_allows_output_link_beside_grey_image(tmp_path):
    from inksweep import compare

    grey = tmp_path / "ink/grey"
    io.write_tif(tmp_path / "ink/hecate/raw/reading/d+00.tif", np.eye(4, dtype=np.float32))
    image = grey / "seg__ct__d+00.png"
    io.write_png(image, np.zeros((4, 4), dtype=np.uint8))
    before = image.read_bytes()
    target = grey / compare.reference_name("seg", "hecate", "reverse", 0)
    target.symlink_to(image)

    assert compare.export_reference(tmp_path, grey, "seg", ["hecate"], [0]) == 1
    assert image.read_bytes() == before
    assert not target.is_symlink()
    np.testing.assert_array_equal(compare.read_reference(target), np.eye(4, dtype=np.uint8) * 255)
