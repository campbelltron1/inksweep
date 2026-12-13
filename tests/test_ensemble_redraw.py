"""Output depths can differ from the reading depths used to collect statistics."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from inksweep import ensemble as ens
from inksweep import io as iox


@pytest.fixture
def redraw(tmp_path):
    rng = np.random.default_rng(11)
    shape = (9, 11)
    surface = iox.SurfaceVolume(path=None, name="test", layers=np.full((3, *shape), 100, dtype=np.uint8),
                                kind="mem", voxel_size_um=8.64)
    models = ["hecate", "other"]
    for model in models:
        for side in ("reading", "blind"):
            for depth in (0, 1):
                iox.write_tif(ens.map_file(tmp_path, model, side, depth), rng.random(shape, dtype=np.float32))

    def compute(grey=True):
        cfg = ens.EnsembleConfig(models, [0], [0, 1], display_depth=0, grey=grey)
        return ens.compute(tmp_path, surface, cfg)

    return compute


def snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("side, depth", [("reading", 0), ("reading", 1), ("blind", 0), ("blind", 1)])
def test_missing_input_is_optional_until_replacing_an_ensemble(tmp_path, redraw, side, depth):
    source = ens.map_file(tmp_path, "other", side, depth)
    target = ens.map_file(tmp_path, "ensemble", side, depth)
    original = source.read_bytes()
    source.unlink()
    assert redraw()["models"]["hecate"]["depths"] == [0]
    assert not target.exists()

    source.write_bytes(original)
    redraw()
    assert target.is_file()
    source.unlink()
    # A single early write would invalidate the snapshot even with the same CT.
    (tmp_path / "ink" / "valid.tif").write_bytes(b"prior valid map")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="cannot regenerate") as error:
        redraw()
    if side == "reading" and depth == 0:
        assert str(tmp_path / "ink" / "ensemble.tif") in str(error.value)
    else:
        assert str(source) in str(error.value)
        assert str(target) in str(error.value)
    assert snapshot(tmp_path) == before

    source.write_bytes(original)
    redraw()
    assert target.read_bytes() == before[target]


@pytest.mark.parametrize("side", ["reading", "blind"])
@pytest.mark.parametrize("shape", [(1, 11), (9, 1), (7, 11), (2, 9, 11)])
@pytest.mark.parametrize("grey", [False, True])
def test_bad_write_map_shape_stops_before_first_write(tmp_path, redraw, side, shape, grey):
    source = ens.map_file(tmp_path, "other", side, 1)
    original = source.read_bytes()
    for existing in (False, True):
        if existing:
            (tmp_path / "ink" / "valid.tif").write_bytes(b"prior valid map")
        iox.write_tif(source, np.zeros(shape, dtype=np.float32))
        before = snapshot(tmp_path)
        with pytest.raises(ValueError, match="shape .* != surface") as error:
            redraw(grey)
        assert str(source) in str(error.value)
        assert snapshot(tmp_path) == before
        source.write_bytes(original)
        redraw(grey)
        assert iox.read_tif(ens.map_file(tmp_path, "ensemble", side, 1)).shape == (9, 11)


@pytest.mark.parametrize("side, depth", [("reading", 0), ("blind", 1)])
@pytest.mark.parametrize("problem", ["series", "palette", "truncated"])
def test_invalid_reader_tiff_preserves_redraw(tmp_path, redraw, side, depth, problem):
    redraw()
    source = ens.map_file(tmp_path, "other", side, depth)
    values = iox.read_tif(source)
    if problem == "series":
        with tifffile.TiffWriter(source) as tif:
            tif.write(1 - values)
            tif.write(values)
    elif problem == "palette":
        palette = np.tile(np.arange(255, -1, -1, dtype=np.uint16) * 257, (3, 1))
        tifffile.imwrite(source, (values > 0.5).astype(np.uint8), photometric="palette", colormap=palette)
    else:
        tifffile.imwrite(source, values, compression="zlib")
        source.write_bytes(source.read_bytes()[:-4])
    before = snapshot(tmp_path)
    with pytest.raises(ValueError) as error:
        redraw()
    assert str(source) in str(error.value)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("options", [{"rowsperstrip": 3}, {"tile": (16, 16), "compression": "zlib"}])
def test_reader_tiff_storage_preserves_redraw(tmp_path, redraw, options):
    redraw()
    source = ens.map_file(tmp_path, "other", "reading", 0)
    tifffile.imwrite(source, iox.read_tif(source), **options)
    before = snapshot(tmp_path)
    redraw()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("shape", [(1, 11), (9, 11), (2, 9, 11)])
def test_tiff_shape_matches_decoded_first_series(tmp_path, shape):
    path = tmp_path / "series.tif"
    with tifffile.TiffWriter(path) as out:
        out.write(np.zeros(shape, dtype=np.float32), photometric="minisblack")
        out.write(np.zeros((2, 3), dtype=np.uint8))
    assert iox.tif_shape(path) == iox.read_tif(path).shape == shape


@pytest.mark.parametrize("side, depth", [("reading", 0), ("reading", 1), ("blind", 1)])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -0.01, 1.01, np.finfo(np.float32).max])
def test_invalid_reader_probability_stops_affected_ensemble(tmp_path, redraw, side, depth, bad):
    source = ens.map_file(tmp_path, "other", side, depth)
    target = ens.map_file(tmp_path, "ensemble", side, depth)
    values = iox.read_tif(source)
    values[4, 4] = bad
    iox.write_tif(source, values)
    with pytest.raises(ValueError, match="finite probabilities") as error:
        redraw(grey=False)
    assert str(source) in str(error.value)
    assert not target.exists()


@pytest.mark.parametrize("grey", [False, True])
@pytest.mark.parametrize("bad", [np.nan, np.inf, np.finfo(np.float32).max])
def test_ignore_invalid_margin_before_stretch_and_normalization(tmp_path, grey, bad):
    layers = np.full((3, 132, 11), 100, dtype=np.uint8)
    layers[0, -1, -1] = 0
    surface = iox.SurfaceVolume(path=None, name="test", layers=layers, kind="mem")
    cfg = ens.EnsembleConfig(["hecate", "other"], [0], [0], display_depth=0, grey=grey)

    def run(margin):
        inputs = {}
        for model, value in zip(cfg.models, (0., 1.)):
            for side in ("reading", "blind"):
                m = np.full(layers.shape[1:], value, np.float32)
                m[-1, -1] = margin
                path = ens.map_file(tmp_path, model, side, 0)
                iox.write_tif(path, m)
                inputs[path] = path.read_bytes()
        with np.errstate(over="raise", invalid="raise"):
            ens.compute(tmp_path, surface, cfg)
        outputs = snapshot(tmp_path)
        for path, contents in inputs.items():
            assert outputs.pop(path) == contents
        return outputs

    assert run(bad) == run(0)


@pytest.mark.parametrize("bad", [1 + 1e-10, -1e-50, 0.5 + 0.5j])
def test_check_probability_before_float32_conversion(tmp_path, redraw, bad):
    source = ens.map_file(tmp_path, "other", "reading", 0)
    iox.write_tif(source, np.full((9, 11), bad))
    with pytest.raises(ValueError, match="finite probabilities"):
        redraw()
    assert not (tmp_path / "ink" / "valid.tif").exists()


@pytest.mark.parametrize("margin", [False, True])
def test_read_only_reader_map(tmp_path, monkeypatch, margin):
    path = tmp_path / "map.tif"
    pixels = np.full((260, 11), 0.5, np.float32)
    valid = np.ones(pixels.shape, bool)
    if margin:
        valid[128, 0] = valid[-1, -1] = False
        pixels[~valid] = np.nan
    tifffile.imwrite(path, pixels)
    decoded = tifffile.memmap(path, mode="r")
    monkeypatch.setattr(ens, "_decode_reader_map", lambda p: decoded)

    result = ens._reader_map(path, valid)
    np.testing.assert_array_equal(result, np.where(valid, pixels, 0))
    np.testing.assert_array_equal(decoded, pixels)
    assert np.shares_memory(result, decoded) == (not margin)


@pytest.mark.parametrize("side", ["reading", "blind"])
@pytest.mark.parametrize("grey", [False, True])
@pytest.mark.parametrize("existing", [False, True])
def test_late_invalid_map_preserves_entire_redraw(tmp_path, redraw, side, grey, existing):
    source = ens.map_file(tmp_path, "other", side, 1)
    original = source.read_bytes()
    if existing:
        redraw(grey)
        (tmp_path / "ink" / "valid.tif").write_bytes(b"previous mask")
    values = iox.read_tif(source)
    values[4, 4] = np.nan
    iox.write_tif(source, values)
    before = snapshot(tmp_path)
    entries = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError, match="finite probabilities"):
        redraw(grey)
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob("*")) == entries

    source.write_bytes(original)
    redraw(grey)
    assert iox.read_tif(tmp_path / "ink" / "valid.tif").all()
    assert ens.map_file(tmp_path, "ensemble", side, 1).is_file()


def test_late_encoder_failure_cleans_partial_files(tmp_path, redraw, monkeypatch):
    redraw()
    (tmp_path / "ink" / "valid.tif").write_bytes(b"old mask")
    before = snapshot(tmp_path)
    entries = set(tmp_path.rglob("*"))

    def fail(path, obj):
        path.write_bytes(b"partial")
        raise OSError("cannot write stats")

    monkeypatch.setattr(iox, "write_json", fail)
    with pytest.raises(OSError, match="cannot write stats"):
        redraw()
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob("*")) == entries


def test_redraw_stages_on_each_destination_filesystem(tmp_path, redraw, monkeypatch):
    redraw()
    before = snapshot(tmp_path)
    entries = set(tmp_path.rglob("*"))
    published = []
    replace = Path.replace

    def check_mount(self, target):
        # Treat each existing output directory as a separate mount.
        assert any(p.parent == target.parent and p.name.startswith(".redraw-") for p in self.parents)
        published.append(target)
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", check_mount)
    redraw()
    assert published[-1] == tmp_path / "ink" / "stats.json"
    assert len(published) == 23
    assert snapshot(tmp_path) == before
    assert set(tmp_path.rglob("*")) == entries


@pytest.mark.parametrize("blocked", ["stats.json", "ensemble/blind"])
def test_blocked_destination_preserves_redraw(tmp_path, redraw, blocked):
    ink = tmp_path / "ink"
    if blocked == "stats.json":
        (ink / blocked).mkdir()
    else:
        (ink / "ensemble").mkdir()
        (ink / blocked).write_bytes(b"not a directory")
    before = snapshot(tmp_path)
    with pytest.raises(OSError):
        redraw()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("surface_name, reader", [("group/crop", "other"), ("crop", "group/model")])
def test_grey_names_stay_in_staging_directory(tmp_path, surface_name, reader):
    surface = iox.SurfaceVolume(path=None, name=surface_name, layers=np.ones((3, 9, 11), np.uint8), kind="mem")
    cfg = ens.EnsembleConfig([reader], [0], [0], display_depth=0)
    iox.write_tif(ens.map_file(tmp_path, reader, "reading", 0), np.ones((9, 11), np.float32))
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="grey image"):
        ens.compute(tmp_path, surface, cfg)
    assert snapshot(tmp_path) == before
    cfg.grey = False
    assert ens.compute(tmp_path, surface, cfg)["surface"] == surface_name


@pytest.mark.parametrize("alias", ["reading", "blind", "raw", "phase", "reversed", "both"])
def test_aliased_map_directories_preserve_readers(tmp_path, redraw, alias):
    ink = tmp_path / "ink"
    reader = ink / "hecate"
    ensemble = ink / "ensemble"
    if alias == "reading":
        ensemble.symlink_to(reader, target_is_directory=True)
    elif alias == "reversed":
        reader.rename(ensemble)
        reader.symlink_to(ensemble, target_is_directory=True)
    elif alias in ("raw", "phase"):
        raw = reader / "raw" / "reading"
        if alias == "phase":
            raw = raw / "phase_0_0"
        raw.mkdir(parents=True)
        (raw / "d+00.tif").write_bytes(b"raw map")
        ensemble.symlink_to(raw, target_is_directory=True)
    else:
        ensemble.mkdir()
        target = reader / "blind" if alias == "blind" else ensemble
        (ensemble / "blind").symlink_to(target, target_is_directory=True)

    # Include the target files even when the directory is reached through a link.
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        redraw()
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("case", ["existing", "dangling", "chain", "raw", "unselected", "stats", "uppercase"])
def test_redraw_preserves_linked_reader_maps(tmp_path, redraw, case):
    ink = tmp_path / "ink"
    source = ens.map_file(tmp_path, "other", "blind", 1)
    target = ens.map_file(tmp_path, "ensemble", "reading", 0)
    if case == "raw":
        source = ink / "other/raw/reading/phase_0_0/d+00.tif"
    if case == "uppercase":
        source = ink / "other/d-05.TIF"
    if case == "unselected":
        source = ink / "other/d-05.tif"
    if case == "stats":
        target = ink / "stats.json"
    source.parent.mkdir(parents=True, exist_ok=True)
    if case in ("existing", "chain"):
        redraw()
        target.write_bytes(source.read_bytes())
        (ink / "stats.json").write_bytes(b"previous stats")
    source.unlink(missing_ok=True)
    if case == "chain":
        (ink / "alias").symlink_to("ensemble/d+00.tif")
        source.symlink_to("../../alias")
    else:
        source.symlink_to(target)

    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="overlap") as error:
        redraw()
    assert str(source) in str(error.value)
    assert source.is_symlink()
    assert snapshot(tmp_path) == before
    assert not list(ink.rglob(".redraw-*"))
    if case not in ("existing", "chain"):
        assert not target.exists()
        assert not (ink / "ensemble").exists()


@pytest.mark.parametrize("case", ["hardlink", "external", "shared", "untouched"])
def test_redraw_allows_independent_reader_entries(tmp_path, redraw, case):
    source = ens.map_file(tmp_path, "hecate", "reading", 0)
    target = ens.map_file(tmp_path, "ensemble", "blind", 1)
    target.parent.mkdir(parents=True)
    original = source.read_bytes()
    if case == "hardlink":
        target.hardlink_to(source)
    else:
        storage = target.with_name("d-05.tif") if case == "untouched" else tmp_path / "external.tif"
        source.rename(storage)
        source.symlink_to(storage)
        if case == "shared":
            target.symlink_to(storage)
    redraw()
    assert source.read_bytes() == original
    assert target.read_bytes() != original


def test_aliased_map_does_not_block_separate_storage(tmp_path, redraw):
    storage = tmp_path / "maps"
    storage.mkdir()
    (tmp_path / "ink" / "ensemble").symlink_to(storage, target_is_directory=True)
    redraw()
    before = snapshot(tmp_path)
    assert (storage / "blind" / "d+01.tif").is_file()
    redraw()
    assert snapshot(tmp_path) == before


def test_aliased_map_protects_reader_outside_ensemble(tmp_path, redraw):
    ink = tmp_path / "ink"
    extra = ink / "extra"
    extra.mkdir()
    (ink / "ensemble").symlink_to(extra, target_is_directory=True)
    surface = iox.SurfaceVolume(path=None, name="test", layers=np.ones((3, 9, 11), np.uint8), kind="mem")
    cfg = ens.EnsembleConfig(["hecate", "other"], [0], [0], display_depth=0, bins={"extra": "fine"})
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        ens.compute(tmp_path, surface, cfg)
    assert snapshot(tmp_path) == before


def test_redraw_protects_unselected_reader_directory(tmp_path, redraw, monkeypatch):
    from inksweep import cli

    ink = tmp_path / "ink"
    extra = ink / "extra"
    extra.mkdir()
    (extra / "d+00.tif").write_bytes(b"unselected reader")
    (ink / "ensemble").symlink_to(extra, target_is_directory=True)
    iox.write_json(tmp_path / "ink.json", {"readers": {"hecate": {}, "other": {}, "extra": {}}})
    surface = iox.SurfaceVolume(path=None, name="test", layers=np.ones((3, 9, 11), np.uint8), kind="mem")
    monkeypatch.setattr(iox, "open_surface", lambda *args, **kwargs: surface)
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        cli.main(["ensemble", str(tmp_path), "--surface", "unused", "--ensemble-models", "hecate,other"])
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("failure", ["denied", "interrupt", "interrupt-after"])
@pytest.mark.parametrize("existing", [False, True])
def test_publication_failure_restores_redraw(tmp_path, redraw, monkeypatch, failure, existing):
    if existing and failure == "denied":
        def no_links(*args):
            raise OSError("hard links unavailable")

        monkeypatch.setattr(Path, "hardlink_to", no_links)

    ink = tmp_path / "ink"
    if existing:
        redraw()
        (ink / "valid.tif").write_bytes(b"old mask")
        (ink / "ensemble.tif").unlink()
        (ink / "ensemble.tif").symlink_to("valid.tif")
        (ink / "stats.json").write_bytes(b"old stats")
    before = snapshot(tmp_path)
    entries = set(tmp_path.rglob("*"))
    replace = Path.replace

    def fail_last(path, target):
        if existing:
            assert any(p.parent == target.parent and p.name.startswith(".redraw-") for p in path.parents)
        if target == ink / "stats.json" and path.parent.name == "ink":
            if failure == "denied":
                raise PermissionError("cannot publish")
            if failure == "interrupt-after":
                replace(path, target)
            raise KeyboardInterrupt
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_last)
        with pytest.raises(PermissionError if failure == "denied" else KeyboardInterrupt):
            redraw()
    assert set(tmp_path.rglob("*")) == entries
    assert snapshot(tmp_path) == before
    if existing:
        assert (ink / "ensemble.tif").readlink() == Path("valid.tif")
    redraw()
    assert iox.read_tif(ink / "valid.tif").all()


@pytest.mark.parametrize("failure", ["restore", "changed"])
def test_failed_restore_reports_recoverable_backup(tmp_path, redraw, monkeypatch, failure):
    redraw()
    ink = tmp_path / "ink"
    mask = ink / "valid.tif"
    mask.write_bytes(b"old mask")
    display = ink / "ensemble.tif"
    display.write_bytes(b"old display")
    replace = Path.replace

    def fail(path, target):
        if target == ink / "stats.json":
            if failure == "changed":
                newer = tmp_path / "other.tif"
                newer.write_bytes(b"another writer")
                replace(newer, mask)
            raise OSError("cannot publish")
        if target == mask and path.read_bytes() == b"old mask":
            raise PermissionError("cannot restore")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="cannot publish") as error:
        redraw()
    assert display.read_bytes() == b"old display"
    if failure == "changed":
        assert mask.read_bytes() == b"another writer"
    backup, = (p for p in ink.rglob("valid.tif") if p != mask)
    assert backup.read_bytes() == b"old mask"
    assert any(str(mask) in note and str(backup) in note for note in error.value.__notes__)


def test_backup_copy_failure_precedes_publication(tmp_path, redraw, monkeypatch):
    import shutil

    redraw()
    (tmp_path / "ink" / "valid.tif").write_bytes(b"old mask")
    before = snapshot(tmp_path)

    def unavailable(*args):
        raise OSError("hard links unavailable")

    def full(*args):
        raise OSError("no space for backup")

    monkeypatch.setattr(Path, "hardlink_to", unavailable)
    monkeypatch.setattr(shutil, "copy2", full)
    with pytest.raises(OSError, match="no space for backup"):
        redraw()
    assert snapshot(tmp_path) == before
    assert not list(tmp_path.rglob(".redraw-*"))


def test_blind_only_output_creates_missing_parent(tmp_path, redraw):
    # Statistics come from d0. Only the blind side has both maps at d1.
    ens.map_file(tmp_path, "other", "reading", 1).unlink()
    surface = iox.SurfaceVolume(path=None, name="test", layers=np.ones((3, 9, 11), np.uint8), kind="mem")
    cfg = ens.EnsembleConfig(["hecate", "other"], [0], [1], display_depth=1)
    ens.compute(tmp_path, surface, cfg)
    assert ens.map_file(tmp_path, "ensemble", "blind", 1).is_file()
    assert not ens.map_file(tmp_path, "ensemble", "reading", 1).exists()


def test_reader_replaced_between_statistics_and_output(tmp_path, redraw, monkeypatch):
    source = ens.map_file(tmp_path, "other", "reading", 0)
    read = ens._decode_reader_map
    replacement = read(source) * 0.5
    redraw()
    before = snapshot(tmp_path)
    reads = []

    def replace_on_second_read(path):
        if path == source:
            reads.append(path)
            if len(reads) == 2:
                iox.write_tif(source, replacement)
        return read(path)

    with monkeypatch.context() as patch:
        patch.setattr(ens, "_decode_reader_map", replace_on_second_read)
        with pytest.raises(ValueError, match="changed") as error:
            redraw()
    assert str(source) in str(error.value)
    assert len(reads) == 2
    before[source] = source.read_bytes()
    assert snapshot(tmp_path) == before
    assert redraw()["models"]["other"]["mean"] == pytest.approx(replacement.mean())


@pytest.mark.parametrize("change", ["statistics", "blind", "appears", "removed", "marker", "unselected"])
def test_reader_change_after_staging(tmp_path, redraw, monkeypatch, change):
    # Reading d0 is used only for statistics. Blind d0 is never used.
    surface = iox.SurfaceVolume(path=None, name="test", layers=np.ones((3, 9, 11), np.uint8), kind="mem")
    cfg = ens.EnsembleConfig(["hecate", "other"], [0], [1], display_depth=1)
    side = "reading" if change == "statistics" else "blind"
    depth = 0 if change in ("statistics", "unselected") else 1
    source = ens.map_file(tmp_path, "other", side, depth)
    if change == "marker":
        source = tmp_path / "ink" / "other" / ".done" / f"blind_{ens.depth_tag(depth)}.json"
    if change == "appears":
        source.unlink()
    ens.compute(tmp_path, surface, cfg)
    mask = tmp_path / "ink" / "valid.tif"
    mask.write_bytes(b"old mask")
    before = snapshot(tmp_path)
    write = iox.write_json

    def change_after_encoding(path, data):
        result = write(path, data)
        if change == "removed":
            source.unlink()
        elif change == "marker":
            write(source, {"pending": True})
        else:
            tifffile.imwrite(source, np.zeros((9, 11), dtype=np.float32))
        return result

    monkeypatch.setattr(iox, "write_json", change_after_encoding)
    if change == "unselected":
        ens.compute(tmp_path, surface, cfg)
        assert mask.read_bytes() != b"old mask"
        return
    with pytest.raises(ValueError, match="changed") as error:
        ens.compute(tmp_path, surface, cfg)
    assert str(source) in str(error.value)
    if change == "removed":
        del before[source]
    else:
        before[source] = source.read_bytes()
    assert snapshot(tmp_path) == before
    assert not list(tmp_path.rglob(".redraw-*"))
