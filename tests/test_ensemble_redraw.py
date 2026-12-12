"""Output depths can differ from the reading depths used to collect statistics."""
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


@pytest.mark.parametrize("shape", [(1, 11), (9, 11), (2, 9, 11)])
def test_tiff_shape_matches_decoded_first_series(tmp_path, shape):
    path = tmp_path / "series.tif"
    with tifffile.TiffWriter(path) as out:
        out.write(np.zeros(shape, dtype=np.float32), photometric="minisblack")
        out.write(np.zeros((2, 3), dtype=np.uint8))
    assert iox.tif_shape(path) == iox.read_tif(path).shape == shape
