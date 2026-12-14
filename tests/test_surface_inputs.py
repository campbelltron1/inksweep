import json

import numpy as np
import pytest
import tifffile
import zarr

from inksweep.io import SurfaceVolume, open_surface


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("lazy", [False, True])
def test_surface_read_rejects_masked_voxels_only_in_requested_region(tmp_path, dtype, lazy):
    values = np.full((2, 3, 4), np.iinfo(dtype).max, dtype=dtype)
    layers = np.ma.array(values, mask=False)
    layers[1, 2, 3] = np.ma.masked

    class LazyLayers:
        shape = layers.shape

        def __getitem__(self, key):
            return layers[key]

    surface = SurfaceVolume(tmp_path, "test", LazyLayers() if lazy else layers, "mem")
    np.testing.assert_array_equal(surface.read(rows=(0, 2)), np.full((2, 2, 4), 255, np.uint8))
    with pytest.raises(ValueError, match="masked voxels"):
        surface.read()
    with pytest.raises(ValueError, match="masked voxels"):
        surface.valid_mask(block=2)

    filled = SurfaceVolume(tmp_path, "test", layers.filled(0), "mem")
    assert not filled.valid_mask()[2, 3]


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_reversed_singleton_surface_can_back_a_tensor(tmp_path, axis):
    import torch

    layers = np.flip(np.expand_dims(np.arange(20, dtype=np.uint8).reshape(4, 5), axis), axis)
    surface = SurfaceVolume(tmp_path, "test", layers, "mem")
    result = surface.read()
    np.testing.assert_array_equal(torch.from_numpy(result).numpy(), layers)
    assert np.shares_memory(result, layers)


@pytest.mark.parametrize("contract", [False, True])
@pytest.mark.parametrize("layout", ["root-array", "level-array", "level-group", "missing-level"])
def test_surface_zarr_level(tmp_path, contract, layout):
    root = tmp_path / ("surface" if contract else "surface.zarr")
    if contract:
        root.mkdir()
    store = root / "layers.zarr" if contract else root
    expected = np.arange(60, dtype=np.uint8).reshape(3, 4, 5)
    if layout == "root-array":
        zarr.open_array(str(store), mode="w", shape=expected.shape, dtype=expected.dtype)[:] = expected
    else:
        group = zarr.open_group(str(store), mode="w")
        # Zarr 2 exposes child objects through attribute lookup.
        group.create_group("shape")
        if layout == "level-array":
            zarr.open_array(str(store), path="0", mode="a", shape=expected.shape, dtype=expected.dtype)[:] = expected
        elif layout == "level-group":
            group.create_group("0")

    if layout in ("level-group", "missing-level"):
        with pytest.raises(ValueError, match="zarr group without array '0'"):
            open_surface(root)
    else:
        surface = open_surface(root)
        assert surface.kind == ("contract" if contract else "zarr")
        np.testing.assert_array_equal(surface.read(), expected)
        np.testing.assert_array_equal(surface.read(rows=(1, 3), cols=(2, 5)), expected[:, 1:3, 2:5])


@pytest.mark.parametrize("shape", [(0, 4, 5), (3, 0, 5), (3, 4, 0)])
@pytest.mark.parametrize("contract", [False, True])
def test_empty_zarr_surface(tmp_path, shape, contract):
    root = tmp_path / ("surface" if contract else "empty.zarr")
    if contract:
        root.mkdir()
    store = root / "layers.zarr" if contract else root
    zarr.open_array(str(store), mode="w", shape=shape, chunks=(1, 2, 2), dtype="uint8")

    with pytest.raises(ValueError, match=r"expected nonempty \(L, H, W\)") as exc_info:
        open_surface(root)
    assert str(root) in str(exc_info.value)
    assert str(shape) in str(exc_info.value)


def test_single_voxel_zarr_surface(tmp_path):
    store = tmp_path / "one.zarr"
    expected = np.array([[[37]]], dtype=np.uint8)
    zarr.open_array(str(store), mode="w", shape=expected.shape, dtype=expected.dtype)[:] = expected
    np.testing.assert_array_equal(open_surface(store).read(), expected)


@pytest.fixture(params=["zarr", "tiff"])
def surface(tmp_path, request):
    voxels = np.arange(12, dtype=np.uint8).reshape(1, 3, 4)
    if request.param == "zarr":
        array = zarr.open_array(str(tmp_path / "layers.zarr"), mode="w", shape=voxels.shape, dtype=voxels.dtype)
        array[:] = voxels
    else:
        layers = tmp_path / "layers"
        layers.mkdir()
        tifffile.imwrite(layers / "00.tif", voxels[0])
    return tmp_path, voxels


@pytest.mark.parametrize("value, override", [(None, None), ([], None), ("voxel_um", None), (2, None), ([], 3)])
def test_surface_metadata_requires_object(surface, value, override):
    root, _ = surface
    metadata = root / "surface.json"
    metadata.write_text(json.dumps(value))

    with pytest.raises(ValueError, match="surface.json.*expected a JSON object"):
        open_surface(root, voxel_size_um=override)


@pytest.mark.parametrize(
    "metadata, override, expected_scale",
    [
        (None, None, None),
        ({"voxel_um": "7.91", "extra": [1]}, None, 7.91),
        ({"voxel_um": 8}, 3, 3),
        ({"voxel_size_um": "unknown", "voxel_um": "8.64"}, None, 8.64),
        ({"voxel_size_um": True, "voxel_um": "8.64"}, None, 8.64),
        ({"voxel_size_um": False}, None, None),
        ({"voxel_size_um": 10**400}, 9.362, 9.362),
    ],
)
def test_surface_metadata_objects_preserve_pixels(surface, metadata, override, expected_scale):
    root, voxels = surface
    if metadata is not None:
        (root / "surface.json").write_text(json.dumps(metadata))

    opened = open_surface(root, voxel_size_um=override)
    assert opened.meta == (metadata or {})
    assert opened.voxel_size_um == expected_scale
    np.testing.assert_array_equal(opened.read(), voxels)


@pytest.mark.parametrize("value", [0, -2, "nan", "inf", "-inf", "1e400", pytest.param(10**400, id="overflow")])
@pytest.mark.parametrize("source", ["metadata", "override"])
def test_invalid_voxel_size(surface, value, source):
    root, _ = surface
    (root / "surface.json").write_text(json.dumps({"voxel_size_um": value if source == "metadata" else 9}))
    override = value if source == "override" else None
    with pytest.raises(ValueError, match="voxel size must be finite and positive"):
        open_surface(root, voxel_size_um=override)


def test_boolean_override_is_not_a_voxel_size(surface):
    root, _ = surface
    with pytest.raises(ValueError, match="voxel size must be finite and positive"):
        open_surface(root, voxel_size_um=True)


@pytest.mark.parametrize("entry", ["layers.zarr", ".zgroup", ".zarray", "zarr.json"])
@pytest.mark.parametrize("nested", [False, True])
def test_broken_zarr_link_does_not_select_tiffs(tmp_path, entry, nested):
    folder = tmp_path / "layers" if nested else tmp_path
    folder.mkdir(exist_ok=True)
    tifffile.imwrite(folder / "00.tif", np.full((3, 4), 7, np.uint8))
    assert open_surface(tmp_path).kind == "tiffdir"

    (tmp_path / entry).symlink_to("offline")
    with pytest.raises(FileNotFoundError) as exc:
        open_surface(tmp_path)
    assert exc.value.filename == str(tmp_path / entry)


def test_broken_metadata_link_does_not_drop_voxel_size(surface):
    root, voxels = surface
    metadata = root / "surface.json"
    metadata.symlink_to("scale.json")
    with pytest.raises(FileNotFoundError) as exc:
        open_surface(root)
    assert exc.value.filename == str(metadata)

    (root / "scale.json").write_text('{"voxel_size_um": 2.4}')
    opened = open_surface(root)
    assert opened.voxel_size_um == 2.4
    np.testing.assert_array_equal(opened.read(), voxels)


@pytest.mark.parametrize("field", ["voxel_size_um", r"voxel_\u0073ize_um", "step"])
def test_surface_metadata_rejects_duplicate_fields(surface, field):
    root, voxels = surface
    path = root / "surface.json"
    key = "step" if field == "step" else "voxel_size_um"
    path.write_text('{"%s": 2.4, "%s": 9}' % (key, field))
    with pytest.raises(ValueError, match=f"surface.json.*duplicate.*{key}"):
        open_surface(root)

    # A field in a separate object is independent of the top-level scale.
    path.write_text('{"voxel_size_um": 2.4, "source": {"voxel_size_um": 9}}')
    opened = open_surface(root)
    assert opened.voxel_size_um == 2.4
    assert opened.meta["source"]["voxel_size_um"] == 9
    np.testing.assert_array_equal(opened.read(), voxels)
