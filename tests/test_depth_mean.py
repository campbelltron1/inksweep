"""Depth means are computed on both sides before any TIFF is replaced."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from inksweep import ensemble as E
from inksweep import io as iox
from inksweep.cli import main


def snapshot(root):
    return {p: p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


@pytest.fixture
def inputs(tmp_path):
    for side in ("reading", "blind"):
        for depth in range(3):
            iox.write_tif(E.map_file(tmp_path, "reader", side, depth), np.full((2, 4), depth / 4, np.float32))
    return ["depth-mean", str(tmp_path), "--model", "reader", "--offsets", "0,1", "--depths", "0,1"]


@pytest.mark.parametrize("side", ["reading", "blind"])
@pytest.mark.parametrize("problem", ["missing", "row", "column", "rgb", "corrupt", "series", "palette"])
def test_late_input_failure_preserves_all_outputs(tmp_path, inputs, capsys, side, problem):
    args = [*inputs, "--name", "derived"]
    assert main(args) == 0
    capsys.readouterr()
    # A successful first window would now change the published TIFF.
    iox.write_tif(E.map_file(tmp_path, "reader", "reading", 0), np.full((2, 4), 0.75, np.float32))
    bad = E.map_file(tmp_path, "reader", side, 2)
    original = bad.read_bytes()
    if problem == "missing":
        bad.unlink()
    elif problem == "corrupt":
        # Leave metadata readable but damage the compressed strip.
        with tifffile.TiffFile(bad) as tif:
            offset = tif.pages[0].dataoffsets[0]
            size = tif.pages[0].databytecounts[0]
        with bad.open("r+b") as stream:
            stream.seek(offset)
            stream.write(bytes(size))
    elif problem == "series":
        with tifffile.TiffWriter(bad) as tif:
            tif.write(np.zeros((2, 4), np.float32))
            tif.write(np.ones((2, 4), np.float32))
    elif problem == "palette":
        palette = np.tile(np.arange(255, -1, -1, dtype=np.uint16) * 257, (3, 1))
        tifffile.imwrite(bad, np.ones((2, 4), np.uint8), photometric="palette", colormap=palette)
    elif problem == "rgb":
        tifffile.imwrite(bad, np.zeros((2, 4, 3), np.float32), photometric="rgb")
    else:
        shape = {"row": (1, 4), "column": (2, 1)}[problem]
        iox.write_tif(bad, np.zeros(shape, np.float32))

    before = snapshot(tmp_path)
    assert main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert str(bad) in captured.err
    assert snapshot(tmp_path) == before

    if problem == "missing":
        assert main([*inputs, "--name", "partial"]) == 0
        assert not E.map_file(tmp_path, "partial", side, 1).exists()
        assert E.map_file(tmp_path, "partial", "reading", 0).is_file()
    bad.write_bytes(original)
    assert main(args) == 0
    np.testing.assert_array_equal(iox.read_tif(E.map_file(tmp_path, "derived", "reading", 0)), 0.5)


@pytest.mark.parametrize("value", [0.25 + 1j, complex(0.25, np.nan), np.nan, np.inf, 1e100, np.finfo(np.float32).max])
def test_depth_mean_rejects_invalid_samples(tmp_path, inputs, capsys, value):
    args = [*inputs, "--name", "derived"]
    assert main(args) == 0
    capsys.readouterr()
    iox.write_tif(E.map_file(tmp_path, "reader", "reading", 0), np.ones((2, 4), np.float32))
    bad = E.map_file(tmp_path, "reader", "blind", 2)
    image = np.zeros((2, 4), dtype=np.asarray(value).dtype)
    image[-1, -1] = value
    tifffile.imwrite(bad, image)
    if value == float(np.finfo(np.float32).max):
        # Both maps fit in float32, but the second window's sum does not.
        tifffile.imwrite(E.map_file(tmp_path, "reader", "blind", 1), image)

    before = snapshot(tmp_path)
    assert main(args) == 1
    assert str(bad) in capsys.readouterr().err
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("obstruction", ["same", "alias", "blind", "directory", "file", "dangling"])
def test_destination_conflicts_precede_writes(tmp_path, inputs, capsys, obstruction):
    dest = tmp_path / "ink" / "derived"
    name = "derived"
    if obstruction == "same":
        name = "reader"
    elif obstruction == "alias":
        dest.symlink_to("reader", target_is_directory=True)
    else:
        dest.mkdir()
        blind = dest / "blind"
        if obstruction == "blind":
            blind.symlink_to(".", target_is_directory=True)
        elif obstruction == "directory":
            E.map_file(tmp_path, name, "blind", 1).mkdir(parents=True)
        elif obstruction == "file":
            blind.write_bytes(b"keep")
        else:
            blind.symlink_to("missing", target_is_directory=True)
    before = snapshot(tmp_path)
    assert main([*inputs, "--name", name]) == 1
    assert str(tmp_path / "ink" / name) in capsys.readouterr().err
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("depth, offset, wrapped", [(100, 100, -56), (-100, -100, 56)])
def test_depth_mean_widens_before_adding_offsets(tmp_path, depth, offset, wrapped):
    for side in ("reading", "blind"):
        for d, value in [(depth, 0), (depth + offset, 0.75), (wrapped, 0.25)]:
            iox.write_tif(E.map_file(tmp_path, "reader", side, d), np.full((2, 4), value, np.float32))

    # Each occurrence of an offset contributes to the mean.
    name = E.depth_mean(tmp_path, "reader", np.array([0, offset, offset], np.int8), [np.int8(depth)])
    assert name == f"reader_dmean0_{offset}_{offset}"
    for side in ("reading", "blind"):
        np.testing.assert_array_equal(iox.read_tif(E.map_file(tmp_path, name, side, depth)), 0.5)


@pytest.mark.parametrize("bad", [0.5, True, np.bool_(False)])
@pytest.mark.parametrize("field", ["depth", "offset"])
def test_depth_mean_rejects_noninteger_indices(tmp_path, inputs, bad, field):
    before = snapshot(tmp_path)
    depths = [0, bad] if field == "depth" else [0]
    offsets = [0, bad] if field == "offset" else [0]
    with pytest.raises(E.DepthMeanInputError, match=field):
        E.depth_mean(tmp_path, "reader", offsets, depths, "derived")
    assert snapshot(tmp_path) == before


def test_depth_mean_requires_offsets(tmp_path):
    with pytest.raises(E.DepthMeanInputError, match="at least one offset"):
        E.depth_mean(tmp_path, "reader", [], [0])


def test_depth_mean_cleans_staging_on_late_write_failure(tmp_path, monkeypatch):
    source = np.full((2, 4), 0.25, dtype=np.float32)
    for side in ("reading", "blind"):
        iox.write_tif(E.map_file(tmp_path, "reader", side, 0), source)

    write_tif = iox.write_tif
    writes = []

    def fail_second(path, data):
        writes.append(path)
        if len(writes) == 2:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"incomplete TIFF")
            raise OSError("test disk write failure")
        return write_tif(path, data)

    before = sorted(tmp_path.rglob("*"))
    monkeypatch.setattr(iox, "write_tif", fail_second)
    with pytest.raises(OSError, match="test disk write failure"):
        E.depth_mean(tmp_path, "reader", [0], [0], "derived")
    assert len(writes) == 2
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["denied", "interrupt-before", "interrupt-after"])
def test_final_rename_failure_restores_both_sides(tmp_path, inputs, monkeypatch, existing, failure):
    if existing:
        E.depth_mean(tmp_path, "reader", [0, 1], [0, 1], "derived")
    iox.write_tif(E.map_file(tmp_path, "reader", "reading", 0), np.full((2, 4), 0.75, np.float32))
    last = E.map_file(tmp_path, "derived", "blind", 1)
    before = snapshot(tmp_path)
    replace = Path.replace

    def fail_last(path, target):
        if target == last and path.suffix == ".tif":
            if failure == "denied":
                raise PermissionError("rename denied")
            if failure == "interrupt-after":
                replace(path, target)
            raise KeyboardInterrupt
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_last)
        with pytest.raises(PermissionError if failure == "denied" else KeyboardInterrupt):
            E.depth_mean(tmp_path, "reader", [0, 1], [0, 1], "derived")
    assert snapshot(tmp_path) == before
    E.depth_mean(tmp_path, "reader", [0, 1], [0, 1], "derived")
    np.testing.assert_array_equal(iox.read_tif(last), 0.375)


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("side", ["reading", "blind"])
def test_publication_preserves_linked_inputs_of_incomplete_windows(tmp_path, side, available):
    target = E.map_file(tmp_path, "derived", "reading", 1)
    source = E.map_file(tmp_path, "reader", side, 1)
    source.parent.mkdir(parents=True)
    source.symlink_to(target)
    if available:
        iox.write_tif(target, np.full((2, 4), 0.125, np.float32))
    for d in (2, 4):
        iox.write_tif(E.map_file(tmp_path, "reader", "reading", d), np.full((2, 4), d / 4, np.float32))

    # Depth 1 is complete. Depth 0 will use the linked input once depth 3 arrives.
    before = snapshot(tmp_path)
    with pytest.raises(E.DepthMeanInputError, match="overlaps a selected input map"):
        E.depth_mean(tmp_path, "reader", [1, 3], [1, 0], "derived")
    assert snapshot(tmp_path) == before
    assert source.readlink() == target
    E.depth_mean(tmp_path, "reader", [1, 3], [1, 0], "safe")
    np.testing.assert_array_equal(iox.read_tif(E.map_file(tmp_path, "safe", "reading", 1)), 0.75)


@pytest.mark.parametrize("side", ["reading", "blind"])
def test_rewriting_input_between_windows_preserves_outputs(tmp_path, inputs, monkeypatch, side):
    args = [*inputs, "--name", "derived"]
    assert main(args) == 0
    outputs = tmp_path / "ink/derived"
    before = snapshot(outputs)
    shared = E.map_file(tmp_path, "reader", side, 1)
    replacement = iox.write_tif(tmp_path / "new.tif", np.full((2, 4), 0.75, np.float32))
    read = E._read_mean_map
    inode = shared.stat().st_ino

    def rewrite(path):
        image = read(path)
        if path == shared:
            # Depths 0 and 1 read the same file. Change its contents without replacing its inode.
            shared.write_bytes(replacement.read_bytes())
        return image

    with monkeypatch.context() as patch:
        patch.setattr(E, "_read_mean_map", rewrite)
        with pytest.raises(E.DepthMeanInputError, match="changed") as error:
            E.depth_mean(tmp_path, "reader", [0, 1], [0, 1], "derived")
    assert str(shared) in str(error.value)
    assert shared.stat().st_ino == inode
    assert snapshot(outputs) == before
    assert main(args) == 0
    for depth, expected in enumerate((0.375, 0.625)):
        np.testing.assert_array_equal(read(E.map_file(tmp_path, "derived", side, depth)), expected)


def test_mean_window_owns_accumulator(monkeypatch):
    # A decoder can return a view of the same scratch space on each call.
    scratch = np.empty((3, 4), np.float32)
    values = [0.125, 0.5, 0.875]

    def decode(path):
        scratch.fill(values[int(path.stem)])
        view = scratch.view()
        view.flags.writeable = False
        return view

    monkeypatch.setattr(E, "_read_mean_map", decode)
    result = E._mean_window([Path(f"{i}.tif") for i in range(3)])
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, 0.5)
    np.testing.assert_array_equal(scratch, 0.875)


@pytest.mark.parametrize("state", ["complete", "pending", "dangling"])
def test_depth_mean_preserves_sweep_outputs(tmp_path, inputs, capsys, state):
    args = [*inputs, "--name", "other"]
    assert main(args) == 0
    capsys.readouterr()
    marker = tmp_path / "ink" / "other" / ".done" / "blind_d+01.json"
    marker.parent.mkdir()
    if state == "dangling":
        marker.symlink_to("missing")
    else:
        iox.write_json(marker, {"write_pending": state == "pending"})
    if state == "pending":
        E.map_file(tmp_path, "other", "blind", 1).unlink()
    iox.write_tif(E.map_file(tmp_path, "reader", "reading", 0), np.full((2, 4), 0.75, np.float32))
    before = snapshot(tmp_path)
    assert main(args) == 1
    error = capsys.readouterr().err
    assert str(marker) in error and "--name" in error
    assert snapshot(tmp_path) == before
    # A receipt for another depth must not block refreshing an unrelated window.
    assert main([*inputs[:-1], "0", "--name", "other"]) == 0
    np.testing.assert_array_equal(iox.read_tif(E.map_file(tmp_path, "other", "reading", 0)), 0.5)


@pytest.mark.parametrize("layout", ["nested", "raw", "linked_model", "linked_blind"])
def test_depth_mean_cannot_replace_another_readers_maps(tmp_path, inputs, capsys, layout):
    root = tmp_path / "ink"
    other = root / "other"
    iox.write_json(other / ".done/blind_d+00.json", {"reader": "other", "side": "blind", "depth": 0})
    for subdir in ("blind", "raw/blind"):
        iox.write_tif(other / subdir / "d+00.tif", np.ones((2, 4), np.float32))

    name = "derived"
    if layout == "nested":
        name = "other/blind"
    elif layout == "raw":
        name = "other/raw/blind"
    elif layout == "linked_model":
        (root / name).symlink_to(other / "blind", target_is_directory=True)
    else:
        (root / name).mkdir()
        (root / name / "blind").symlink_to(other / "blind", target_is_directory=True)

    before = snapshot(tmp_path)
    assert main([*inputs, "--name", name]) == 1
    assert "--name" in capsys.readouterr().err
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("name", ["ensemble", "Ensemble", "linked"])
def test_depth_mean_preserves_ensemble_maps(tmp_path, inputs, capsys, name):
    root = tmp_path / "ink"
    if name == "linked":
        (root / name).mkdir()
        (root / "ensemble").symlink_to(name, target_is_directory=True)
    for side in ("reading", "blind"):
        iox.write_tif(E.map_file(tmp_path, "ensemble", side, 0), np.ones((2, 4), np.float32))

    before = snapshot(tmp_path)
    assert main([*inputs, "--name", name]) == 1
    assert "--name" in capsys.readouterr().err
    assert snapshot(tmp_path) == before
    assert main([*inputs, "--name", "ensemble_mean"]) == 0
