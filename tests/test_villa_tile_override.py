from pathlib import Path

from inksweep.runner import make_specs


def plugin_at(tmp_path: Path, fields: str) -> str:
    path = tmp_path / "variant.py"
    path.write_text(
        "from dataclasses import replace\n"
        "from inksweep.readers.villa import villa_reader\n"
        "def custom(*args): return args[-1]\n"
        "base = villa_reader('variant', (), tile=16, depth=3)\n"
        "READER = replace(base, " + fields + ")\n"
    )
    return str(path)


def test_tile_override_retains_custom_forward_and_reader_settings(tmp_path):
    plugin = plugin_at(tmp_path, "forward=custom, blend='constant', reference_batch=2, voxel_size_um=2.4")
    resized, = make_specs(["variant"], [plugin], {"variant": {"tile": 8, "stride": 3}})
    assert resized.voxel_size_um == 2.4
    assert resized.forward.__name__ == "custom"
    assert (resized.tile, resized.stride, resized.blend, resized.reference_batch) == (8, 3, "constant", 2)


def test_tile_override_retains_custom_tile_callbacks(tmp_path):
    plugin = plugin_at(tmp_path, "load=custom, preprocess=custom, postprocess=custom, options={}")
    resized, = make_specs(["variant"], [plugin], {"variant": {"tile": 8}})
    assert resized.tile == 8
    assert resized.load is resized.preprocess is resized.postprocess
    assert resized.load.__name__ == "custom"


def test_tile_override_updates_builtin_tile_callbacks():
    resized, = make_specs(["ink9_s42"], overrides={"ink9_s42": {"tile": 64}})
    assert (resized.tile, resized.stride) == (64, 32)
    assert resized.load.keywords["expect"]["crop_size"] == [17, 64, 64]
    assert resized.preprocess.keywords["normaliser"].n == 17 * 64 * 64
    assert resized.postprocess.keywords["tile"] == 64
