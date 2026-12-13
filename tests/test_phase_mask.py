import zipfile

import numpy as np
import pytest
import tifffile

from inksweep.io import load_phase_mask


@pytest.mark.parametrize("shape", [(3, 5), (5, 3), (6, 9), (8, 11), (7, 3), (2, 10), (0, 5), (5, 0)])
def test_node_mask_clips_partial_nodes_and_pads_with_false(tmp_path, shape):
    path = tmp_path / "nodes.npz"
    source = np.array([[0, 2, 4], [4, 1, 2]], dtype=np.int16)
    np.savez_compressed(path, source=source)
    expected = np.zeros(shape, bool)
    for row in range(min(shape[0], 6)):
        for col in range(min(shape[1], 9)):
            expected[row, col] = source[row // 3, col // 3] in (2, 4)
    actual = load_phase_mask(f"npz:{path}:2,4:3", shape)
    assert actual.dtype == bool
    np.testing.assert_array_equal(actual, expected)


def test_crop_selects_only_intersecting_nodes(tmp_path, monkeypatch):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=np.ones((12, 30), dtype=np.int32))
    isin = np.isin

    def check_extent(nodes, values):
        assert nodes.shape == (1, 2)
        return isin(nodes, values)

    monkeypatch.setattr(np, "isin", check_extent)
    assert load_phase_mask(f"npz:{path}", (4, 21)).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, complex(1, np.nan)])
def test_nonfinite_node_cannot_silently_select_first_phase(tmp_path, bad):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=np.array([[1, 0], [4, bad]]))
    with pytest.raises(ValueError, match=r"nodes\.npz.*non-finite"):
        load_phase_mask(f"npz:{path}::3", (4, 4))


def test_ignore_nonfinite_nodes_outside_render(tmp_path):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=np.array([[1., 0., np.nan], [np.inf, 4., 1.]]))
    mask = load_phase_mask(f"npz:{path}::2", (1, 3))
    np.testing.assert_array_equal(mask, [[True, True, False]])


@pytest.mark.parametrize("pitch", [0, -1])
def test_node_pitch_must_be_positive(tmp_path, pitch):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=np.ones((1, 1)))
    with pytest.raises(ValueError, match="node pixel size must be positive"):
        load_phase_mask(f"npz:{path}::{pitch}", (4, 5))


@pytest.mark.parametrize("source", [np.array(1), np.ones(3), np.ones((2, 3, 1))])
def test_invalid_node_shape(tmp_path, source):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=source)
    with pytest.raises(ValueError, match="two-dimensional"):
        load_phase_mask(f"npz:{path}", (3, 5))


def test_missing_or_non_array_source(tmp_path):
    path = tmp_path / "nodes.npz"
    np.savez(path, other=np.ones((2, 3)))
    with pytest.raises(ValueError, match="must contain a source array"):
        load_phase_mask(f"npz:{path}", (2, 3))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("source", b"not an array")
    with pytest.raises(ValueError, match="two-dimensional"):
        load_phase_mask(f"npz:{path}", (2, 3))


@pytest.mark.parametrize("kind", ["npy", "npz"])
@pytest.mark.parametrize("dtype", ["U1", "S1"])
def test_text_digits_are_not_phase_labels(tmp_path, kind, dtype):
    path = tmp_path / f"mask.{kind}"
    data = np.array([["0", "1"]], dtype=dtype)
    if kind == "npz":
        np.savez(path, source=data)
    else:
        np.save(path, data)
    with pytest.raises(ValueError, match=rf"mask\.{kind}.*numeric"):
        load_phase_mask(f"{kind}:{path}", data.shape)


def test_wrong_mask_format(tmp_path):
    mask = np.ones((2, 3))
    np.save(tmp_path / "mask.npy", mask)
    np.savez(tmp_path / "nodes.npz", source=mask)
    with pytest.raises(ValueError, match="NPZ archive"):
        load_phase_mask(f"npz:{tmp_path / 'mask.npy'}", mask.shape)
    with pytest.raises(ValueError, match="NPY array"):
        load_phase_mask(f"npy:{tmp_path / 'nodes.npz'}", mask.shape)


@pytest.mark.parametrize("kind", ["npy", "tif"])
def test_render_mask_keeps_nonzero_pixels_and_checks_shape(tmp_path, kind):
    path = tmp_path / f"mask.{kind}"
    data = np.array([[0, -1, 2], [1, 0, 0]], dtype=np.int16)
    (np.save if kind == "npy" else tifffile.imwrite)(path, data)
    mask = load_phase_mask(f"{kind}:{path}", data.shape)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, data != 0)
    with pytest.raises(ValueError, match="!= render"):
        load_phase_mask(f"{kind}:{path}", (3, 2))


def test_one_bit_tiff_mask_uses_stored_bits(tmp_path):
    path = tmp_path / "mask.tif"
    bits = np.array([[False, True, False], [True, True, False]])
    tifffile.imwrite(path, bits, photometric="miniswhite")
    np.testing.assert_array_equal(load_phase_mask(f"tif:{path}", bits.shape), bits)


def test_palette_tiff_mask_uses_indices(tmp_path):
    path = tmp_path / "mask.tif"
    indices = np.array([[0, 1, 2], [2, 0, 1]], dtype=np.uint8)
    palette = np.zeros((3, 256), dtype=np.uint16)
    palette[:, 0] = 65535  # Index zero is white, both nonzero indices are black.
    tifffile.imwrite(path, indices, photometric="palette", colormap=palette)
    np.testing.assert_array_equal(load_phase_mask(f"tif:{path}", indices.shape), indices != 0)


def test_single_node_can_cover_the_entire_render(tmp_path):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=np.array([[4, 0]]))
    mask = load_phase_mask(f"npz:{path}::{2**64}", (4, 5))
    np.testing.assert_array_equal(mask, np.ones((4, 5), bool))


def test_extra_node_mask_fields_are_not_silently_ignored(tmp_path):
    path = tmp_path / "nodes.npz"
    np.savez(path, source=np.array([[1]]))
    with pytest.raises(ValueError, match="expected phase mask"):
        load_phase_mask(f"npz:{path}:1:20:4", (4, 5))


@pytest.mark.parametrize("kind", ["strip", "tile", "series", "shape"])
def test_invalid_tiff_mask_fails_before_decode(tmp_path, monkeypatch, kind):
    path = tmp_path / "mask.tif"
    mask = np.ones((32, 32), dtype=np.uint8)
    if kind == "series":
        with tifffile.TiffWriter(path) as tif:
            tif.write(mask)
            tif.write(1 - mask)
    elif kind == "shape":
        tifffile.imwrite(path, mask[:16])
    else:
        tile = (16, 16) if kind == "tile" else None
        tifffile.imwrite(path, mask, compression="lzw", tile=tile)
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            end = page.dataoffsets[-1] + page.databytecounts[-1]
        path.write_bytes(path.read_bytes()[:end - 1])

    monkeypatch.setattr(tifffile.TiffFile, "asarray", lambda *a, **kw: pytest.fail("decoded invalid mask"))
    with pytest.raises(ValueError, match=r"mask\.tif.*(truncated|single|!= render)"):
        load_phase_mask(f"tif:{path}", mask.shape)


def test_tiff_mask_uses_full_resolution_pyramid(tmp_path):
    path = tmp_path / "mask.tif"
    data = np.arange(48, dtype=np.uint8).reshape(6, 8)
    with tifffile.TiffWriter(path) as tif:
        tif.write(data, subifds=1)
        tif.write(data[::2, ::2], subfiletype=1)
    np.testing.assert_array_equal(load_phase_mask(f"tif:{path}", data.shape), data != 0)


@pytest.mark.parametrize("kind", ["npy", "tif"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_mask_cannot_select_second_phase(tmp_path, kind, bad):
    path = tmp_path / f"mask.{kind}"
    data = np.array([[0, 1], [0, bad]], dtype=np.float32)
    (np.save if kind == "npy" else tifffile.imwrite)(path, data)
    with pytest.raises(ValueError, match=rf"mask\.{kind}.*non-finite"):
        load_phase_mask(f"{kind}:{path}", data.shape)


@pytest.mark.parametrize("kind", ["npy", "tif"])
def test_finite_float_mask_selects_nonzero_pixels(tmp_path, kind):
    path = tmp_path / f"mask.{kind}"
    data = np.array([[0.0, -0.0], [1.0, -0.25]], dtype=np.float32)
    (np.save if kind == "npy" else tifffile.imwrite)(path, data)
    mask = load_phase_mask(f"{kind}:{path}", data.shape)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, data != 0)
