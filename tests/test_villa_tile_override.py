from pathlib import Path

import pytest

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


@pytest.mark.parametrize("tile", [64.75, float("inf"), float("nan"), 0])
def test_invalid_villa_tile_override(tile):
    with pytest.raises(ValueError, match="tile must be a positive integer"):
        make_specs(["ink9_s42"], overrides={"ink9_s42": {"tile": tile}})


@pytest.mark.parametrize("tile", [64, 64.0, "64"])
def test_tile_override_updates_builtin_tile_callbacks(tile):
    resized, = make_specs(["ink9_s42"], overrides={"ink9_s42": {"tile": tile}})
    assert type(resized.tile) is int
    assert (resized.tile, resized.stride) == (64, 32)
    assert resized.load.keywords["expect"]["crop_size"] == [17, 64, 64]
    assert resized.preprocess.keywords["normaliser"].n == 17 * 64 * 64
    assert resized.postprocess.keywords["tile"] == 64


@pytest.mark.parametrize("name, tile, expected", [
    ("ink9_s42", 64, 32), ("ink9_s42", 65, 32), ("ink9_s42", 67, 34), ("hecate", 67, 33),
])
def test_cli_tile_stride(monkeypatch, name, tile, expected):
    from inksweep import cli, runner

    strides = []

    def capture(surface, out, readers, config, **kwargs):
        spec, = make_specs(readers, overrides=kwargs["overrides"])
        strides.append(spec.stride)
        return dict(timings={}, maps=[])

    monkeypatch.setattr(runner, "run", capture)
    args = ["run", "surface", "--out", "out", "--readers", name, "--tile", f"{name}={tile}",
            "--device", "cpu", "--no-ensemble"]
    cli.main(args)
    cli.main(args + ["--stride", f"{name}=23"])
    assert strides == [expected, 23]
