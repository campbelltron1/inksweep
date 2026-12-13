import numpy as np
import pytest
import tifffile

from inksweep.io import open_surface


@pytest.mark.parametrize("nested", [False, True])
def test_duplicate_layer_index(tmp_path, nested):
    folder = tmp_path / "layers" if nested else tmp_path
    folder.mkdir(exist_ok=True)
    for name, value in [("001.tiff", 41), ("1.tif", 73)]:
        tifffile.imwrite(folder / name, np.full((4, 5), value, np.uint8))
    with pytest.raises(ValueError, match=r"duplicate TIFF layer index 1.*001\.tiff.*1\.tif"):
        open_surface(tmp_path)


@pytest.mark.parametrize("nested", [False, True])
def test_broken_layer_link_does_not_shift_depth(tmp_path, nested):
    folder = tmp_path / "layers" if nested else tmp_path
    folder.mkdir(exist_ok=True)
    for i in (0, 2):
        tifffile.imwrite(folder / f"{i}.tif", np.full((4, 5), i, np.uint8))
    target = folder / "middle.tif"
    (folder / "1.tif").symlink_to(target.name)
    with pytest.raises(FileNotFoundError, match=r"1\.tif"):
        open_surface(tmp_path)

    tifffile.imwrite(target, np.ones((4, 5), np.uint8))
    np.testing.assert_array_equal(open_surface(tmp_path).read()[:, 0, 0], [0, 1, 2])


@pytest.mark.parametrize("nested", [False, True])
def test_unique_layer_indices_sort_numerically(tmp_path, nested):
    folder = tmp_path / "layers" if nested else tmp_path
    folder.mkdir(exist_ok=True)
    for name, value in [("10.tiff", 10), ("2.TIF", 2), ("0004.tif", 4), ("aux.tif", 99)]:
        tifffile.imwrite(folder / name, np.full((4, 5), value, np.uint8))
    expected = np.broadcast_to(np.array([2, 4, 10], dtype=np.uint8)[:, None, None], (3, 4, 5))
    np.testing.assert_array_equal(open_surface(tmp_path).read(), expected)


@pytest.mark.parametrize("planarconfig,axes", [
    ("contig", "YXS"), ("separate", "SYX"), ("contig", "YXC"), ("separate", "CYX"),
])
def test_numbered_color_tiff_reads_first_sample(tmp_path, planarconfig, axes):
    first = np.arange(35, dtype=np.uint8).reshape(5, 7)
    rgb = np.stack((first, first + 50, first + 100), axis=-1)
    if planarconfig == "separate":
        rgb = np.moveaxis(rgb, -1, 0)
    tifffile.imwrite(tmp_path / "00.tif", rgb, photometric="rgb", planarconfig=planarconfig,
                     metadata={"axes": axes})
    tifffile.imwrite(tmp_path / "01.tif", first + 1, photometric="minisblack")
    surface = open_surface(tmp_path)
    np.testing.assert_array_equal(surface.read(), np.stack((first, first + 1)))
    np.testing.assert_array_equal(surface.read(rows=(1, 4), cols=(2, 6))[0], first[1:4, 2:6])


@pytest.mark.parametrize("planarconfig", ["contig", "separate"])
def test_numbered_cache_keeps_only_the_first_sample(tmp_path, planarconfig):
    plane = np.arange(35, dtype=np.uint8).reshape(5, 7)
    for i in range(2):
        rgb = np.stack((plane + i, plane + 50, plane + 100), axis=-1 if planarconfig == "contig" else 0)
        tifffile.imwrite(tmp_path / f"{i}.tif", rgb, photometric="rgb", planarconfig=planarconfig)
    stack = open_surface(tmp_path).layers
    for i in range(2):
        np.testing.assert_array_equal(stack[i], plane + i)
        # A contiguous planar view can still keep the other two samples alive.
        assert stack[i].flags.owndata


def test_numbered_cache_reuses_negative_indices(tmp_path):
    for i in range(2):
        tifffile.imwrite(tmp_path / f"{i}.tif", np.full((5, 7), i, np.uint8))
    stack = open_surface(tmp_path).layers
    assert stack[-1] is stack[1]
    assert stack[0] is stack[-2]
    np.testing.assert_array_equal(stack[[-1, 0]], stack[::-1])
    for bad in (-3, 2):
        with pytest.raises(IndexError):
            stack[bad]


@pytest.mark.parametrize("index", [0, 1])
def test_numbered_tiff_requires_one_image_per_file(tmp_path, index):
    gray = np.arange(35, dtype=np.uint8).reshape(5, 7)
    for layer in range(2):
        values = np.stack((gray, gray + 1)) if layer == index else gray
        tifffile.imwrite(tmp_path / f"{layer:02d}.tif", values, photometric="minisblack")
    with pytest.raises(ValueError, match="expected a single 2D layer"):
        open_surface(tmp_path).read()


@pytest.mark.parametrize("index", [0, 1])
def test_numbered_layer_rejects_extra_top_level_page(tmp_path, index):
    image = np.arange(35, dtype=np.uint8).reshape(5, 7)
    for layer in range(2):
        with tifffile.TiffWriter(tmp_path / f"{layer:02d}.tif") as tif:
            tif.write(image, photometric="minisblack")
            if layer == index:
                tif.write(image[:2], photometric="minisblack")
    with pytest.raises(ValueError, match=rf"{index:02d}\.tif: expected a single 2D layer"):
        open_surface(tmp_path).read()


def test_standalone_stack_rejects_multiple_series(tmp_path):
    path = tmp_path / "volume.tif"
    stack = np.arange(70, dtype=np.uint8).reshape(2, 5, 7)
    with tifffile.TiffWriter(path) as tif:
        tif.write(stack, photometric="minisblack")
        tif.write(stack[0].astype(np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="expected one TIFF image series"):
        open_surface(path)


def test_numbered_layer_accepts_a_subifd_pyramid(tmp_path):
    image = np.arange(48, dtype=np.uint8).reshape(6, 8)
    with tifffile.TiffWriter(tmp_path / "00.tif") as tif:
        tif.write(image, photometric="minisblack", subifds=1)
        tif.write(image[::2, ::2], photometric="minisblack", subfiletype=1)
    np.testing.assert_array_equal(open_surface(tmp_path).read(), image[None])


@pytest.mark.parametrize("flavor", ["ome", "imagej"])
@pytest.mark.parametrize("axis", ["T", "C"])
def test_grayscale_tiff_rejects_time_and_channel_stacks(tmp_path, flavor, axis):
    path = tmp_path / "stack.tif"
    tifffile.imwrite(
        path, np.zeros((3, 7, 11), dtype=np.uint8),
        photometric="minisblack", metadata={"axes": axis + "YX"}, **{flavor: True},
    )
    with pytest.raises(ValueError, match=rf"TIFF axes {axis}YX"):
        open_surface(path)


@pytest.mark.parametrize("settings", [
    {},
    {"metadata": None},
    {"ome": True, "metadata": {"axes": "ZYX"}},
    {"imagej": True, "metadata": {"axes": "ZYX"}},
])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_grayscale_tiff_accepts_depth_and_generic_pages(tmp_path, settings, dtype):
    path = tmp_path / "depth.tif"
    expected = np.arange(3 * 7 * 11, dtype=np.uint8).reshape(3, 7, 11)
    values = expected if dtype == np.uint8 else (expected.astype(dtype) << 8) | 7
    tifffile.imwrite(path, values, photometric="minisblack", **settings)
    surface = open_surface(path)
    np.testing.assert_array_equal(surface.read(), expected)
    np.testing.assert_array_equal(surface.read(rows=(1, 5), cols=(2, 8)), expected[:, 1:5, 2:8])


@pytest.mark.parametrize("planarconfig,shape", [
    ("contig", (7, 11, 3)),
    ("separate", (3, 7, 11)),
])
def test_color_tiff_cannot_be_read_as_a_depth_stack(tmp_path, planarconfig, shape):
    path = tmp_path / "rgb.tif"
    tifffile.imwrite(path, np.zeros(shape, dtype=np.uint8),
                     photometric="rgb", planarconfig=planarconfig)
    with pytest.raises(ValueError, match="expected a multi-page"):
        open_surface(path)


def test_planar_rgb_cannot_be_labeled_as_depth(tmp_path):
    path = tmp_path / "color.tif"
    tifffile.imwrite(path, np.zeros((3, 7, 11), dtype=np.uint8), photometric="rgb",
                     planarconfig="separate", metadata={"axes": "ZYX"})
    with pytest.raises(ValueError, match="expected a multi-page"):
        open_surface(path)


def _inverse_palette():
    return np.tile(np.arange(255, -1, -1, dtype=np.uint16) * 257, (3, 1))


@pytest.mark.parametrize("index", [0, 1])
def test_numbered_palette_indices_are_not_intensities(tmp_path, monkeypatch, index):
    plane = np.arange(35, dtype=np.uint8).reshape(5, 7)
    if index:
        tifffile.imwrite(tmp_path / "0.tif", plane, photometric="minisblack")
    tifffile.imwrite(tmp_path / f"{index}.tif", plane, photometric="palette", colormap=_inverse_palette())
    if index:
        stack = open_surface(tmp_path).layers
        np.testing.assert_array_equal(stack[0], plane)

    monkeypatch.setattr(tifffile.TiffPage, "asarray", lambda *a, **kw: pytest.fail("decoded palette"))
    with pytest.raises(ValueError, match=rf"{index}\.tif: .*palette"):
        if index:
            stack[index]
        else:
            open_surface(tmp_path)


@pytest.mark.parametrize("mixed", [False, True])
def test_palette_depth_stack_fails_before_decode(tmp_path, monkeypatch, mixed):
    path = tmp_path / "depth.tif"
    data = np.arange(105, dtype=np.uint8).reshape(3, 5, 7)
    if mixed:
        # ImageJ groups all three pages as ZYX even with a palette on the last page.
        with tifffile.TiffWriter(path) as tif:
            tif.write(data[0], metadata=None, description="ImageJ=1.53\nimages=3\nslices=3\n")
            tif.write(data[1], metadata=None)
            tif.write(data[2], metadata=None, photometric="palette", colormap=_inverse_palette())
    else:
        tifffile.imwrite(path, data, photometric="palette", colormap=_inverse_palette())

    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", lambda *a, **kw: pytest.fail("decoded palette"))
    with pytest.raises(ValueError, match=r"depth\.tif: .*palette"):
        open_surface(path)


@pytest.mark.parametrize("layout", ["first", "last", "stack", "tiled"])
def test_truncated_surface_rejected_before_decode(tmp_path, monkeypatch, layout):
    # A decoder that pads a short strip with zeros can return an exact match here.
    plane = np.zeros((32, 32), dtype=np.uint8)
    if layout in ("first", "last"):
        path = tmp_path
        bad = path / ("0.tif" if layout == "first" else "1.tif")
        tifffile.imwrite(bad, plane, compression="lzw")
        if layout == "last":
            tifffile.imwrite(path / "0.tif", plane)
    else:
        path = bad = tmp_path / "volume.tif"
        tile = (16, 16) if layout == "tiled" else None
        tifffile.imwrite(path, np.stack((plane, plane)), photometric="minisblack", compression="lzw", tile=tile)
    with tifffile.TiffFile(bad) as tif:
        page = tif.pages[-1]
        end = page.dataoffsets[-1] + page.databytecounts[-1]
    bad.write_bytes(bad.read_bytes()[:end - 1])

    stack = open_surface(path).layers if layout == "last" else None
    for cls in (tifffile.TiffPage, tifffile.TiffPageSeries):
        monkeypatch.setattr(cls, "asarray", lambda *a, **kw: pytest.fail("decoded truncated data"))
    with pytest.raises(ValueError, match=rf"{bad.name}: .*truncated"):
        if stack is None:
            open_surface(path)
        else:
            stack[1]
