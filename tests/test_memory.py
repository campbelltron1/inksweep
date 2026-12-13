"""GPU memory: the allocator cap, per-map and per-reader peaks, and out-of-memory handling in ``inksweep bench``.

Everything but the last test runs on the CPU (the CUDA calls are faked or absent there).
"""
from pathlib import Path
from types import SimpleNamespace

import json

import numpy as np
import pytest
import tifffile
import torch
from torch import nn

from inksweep import bench as B
from inksweep import cli, io as iox
from inksweep import sweep as S
from inksweep.readers.spec import ReaderSpec
from inksweep.runner import summarise_records

W_LAYERS, TILE, STRIDE = 5, 32, 16


class DepthMean(nn.Module):
    def forward(self, x):                                  # x [B, 1, Z, p, p]
        return (x.mean(2) - 0.4) * 6.0


def fake_spec(name="fake"):
    def pre(stack):
        return (stack.to(torch.float32) / 255.0)[:, None]

    return ReaderSpec(name=name, window_layers=W_LAYERS, voxel_size_um=9.0, tile=TILE, stride=STRIDE,
                      load=lambda paths, device: DepthMean().to(device).eval(), preprocess=pre,
                      forward=lambda m, x: m(x), postprocess=lambda lg: lg.float().sigmoid(), batched=True,
                      reference_batch=3)


def surface():
    vol = np.random.default_rng(0).integers(1, 255, size=(11, 70, 101), dtype=np.uint8)
    vol[:, :, :12] = 0
    return iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)


@pytest.mark.parametrize("name", [".", ".."])
def test_reader_spec_rejects_dot_components(name):
    with pytest.raises(ValueError, match="reader name must not be"):
        fake_spec(name)


def test_reader_spec_rejects_embedded_nul():
    with pytest.raises(ValueError, match="reader name must not contain a NUL character"):
        fake_spec("invalid\0reader")


@pytest.mark.parametrize("voxel_size_um", [float("nan"), float("inf")])
def test_reader_spec_rejects_nonfinite_voxel_size(voxel_size_um):
    with pytest.raises(ValueError, match="voxel_size_um must be finite and positive"):
        fake_spec().with_options(voxel_size_um=voxel_size_um)


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), float("-inf"), -0.01])
def test_reader_spec_rejects_invalid_resample_tolerance(tolerance):
    with pytest.raises(ValueError, match="resample_tolerance must be finite and non-negative"):
        fake_spec().with_options(resample_tolerance=tolerance)


def test_reader_spec_resamples_outside_tolerance():
    spec = fake_spec()
    assert spec.needs_resampling(18.0)
    assert not spec.needs_resampling(9.45)

    exact = spec.with_options(resample_tolerance=0.0)
    assert exact.needs_resampling(9.45)
    assert not exact.needs_resampling(9.0)


def test_bench_config_writes_maps_below_reader_directory(tmp_path):
    spec = fake_spec("fake.v1")
    report = B.bench_config(surface(), [spec], {spec.name: []}, {"mode": "exact"},
                            tmp_path, depths=[0], device="cpu")

    assert report["readers"][spec.name]["maps"] == 1
    ink_dir = tmp_path / "ink"
    assert list(ink_dir.iterdir()) == [ink_dir / spec.name]
    assert list((ink_dir / spec.name).rglob("*.tif"))


def test_cap_gpu_memory(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(total_memory=80 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda f, dev=None: calls.append((f, dev)))
    dev = torch.device("cuda", 0)
    assert S.cap_gpu_memory(dev, 20) == pytest.approx(0.25)
    assert calls == [(pytest.approx(0.25), dev)]
    assert S.cap_gpu_memory(dev, 200) == 1.0                      # never above the card
    assert S.cap_gpu_memory(dev, None) is None                     # a later uncapped sweep lifts the cap ...
    assert calls[-1] == (1.0, dev) and len(calls) == 3
    assert S.cap_gpu_memory(dev, None) is None and len(calls) == 3  # ... once
    assert S.cap_gpu_memory(torch.device("cpu"), 20) is None and len(calls) == 3
    with pytest.raises(ValueError):
        S.cap_gpu_memory(dev, 0)
    with pytest.raises(ValueError):
        S.SweepConfig(depths=[0], max_gpu_mem_gb=-1).validate()


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_cuda_allocator_cap_config_is_rejected(cap):
    with pytest.raises(ValueError, match="finite and positive"):
        S.SweepConfig(depths=[0], max_gpu_mem_gb=cap).validate()

@pytest.mark.parametrize("cap", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_cuda_allocator_cap_does_not_call_cuda(cap, monkeypatch):
    def unexpected_cuda_call(*args, **kwargs):
        pytest.fail("invalid cap reached the CUDA allocator")

    monkeypatch.setattr(torch.cuda, "current_device", unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "get_device_properties", unexpected_cuda_call)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", unexpected_cuda_call)
    with pytest.raises(ValueError, match="finite and positive"):
        S.cap_gpu_memory(torch.device("cuda"), cap)


def test_map_records_carry_peaks(tmp_path):
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",), mode="exact")
    sweep = S.Sweep(surface(), tmp_path / "m", cfg, device="cpu")
    spec = fake_spec()
    rec = sweep.run_map(spec, spec.load(None, sweep.device), 0, "reverse")
    assert rec.tiles > 0
    assert rec.gpu_peak_allocated_mb is None and rec.gpu_peak_reserved_mb is None      # not measured off CUDA


def test_per_reader_summary_takes_the_largest_peak():
    recs = [dict(reader="a", tiles=10, seconds=1.0, gpu_peak_allocated_mb=100.0, gpu_peak_reserved_mb=200.0),
            dict(reader="a", tiles=5, seconds=0.5, gpu_peak_allocated_mb=150.0, gpu_peak_reserved_mb=180.0),
            dict(reader="b", tiles=3, seconds=2.0, gpu_peak_allocated_mb=None, gpu_peak_reserved_mb=None),
            dict(reader="b", tiles=0, seconds=0.0, skipped="window outside the stack"),
            dict(reader="c", tiles=1, seconds=0.25)]                                    # a record without the keys
    s = summarise_records(recs)
    assert s["a"] == dict(maps=2, tiles=15, seconds=1.5, gpu_peak_allocated_mb=150.0, gpu_peak_reserved_mb=200.0)
    assert s["b"]["maps"] == 1 and s["b"]["gpu_peak_reserved_mb"] is None
    assert s["c"]["maps"] == 1 and s["c"]["gpu_peak_allocated_mb"] is None


@pytest.mark.parametrize("error", [
    RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (test)"),
    RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 4096 bytes. "
                 "Error code 12 (Cannot allocate memory)"),
    RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 4096 bytes."),
    MemoryError(),
])
def test_bench_records_out_of_memory_and_goes_on(monkeypatch, tmp_path, error):
    cache_clears = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: cache_clears.append("cuda"))

    def boom(paths, device):
        raise error

    good, bad = fake_spec("good"), fake_spec("bad").with_options(load=boom)
    entry = B.bench_config(surface(), [bad, good], {"good": None, "bad": None}, dict(mode="exact", label="exact"),
                           tmp_path / "b", depths=[0, 1], device="cpu")
    assert entry["readers"]["bad"]["oom"] is True
    assert entry["readers"]["bad"]["error"] == (str(error) or type(error).__name__)
    assert cache_clears == []
    g = entry["readers"]["good"]
    assert g["maps"] == 2 and g["tiles_per_s"] > 0 and g["gpu_peak_reserved_mb"] is None
    report = dict(surface="syn", shape=[11, 70, 101], depths=[0, 1], configs=[entry])
    for metadata in ({}, {"device": "cpu", "max_gpu_mem_gb": None}, {"device": "cuda", "max_gpu_mem_gb": 22}):
        md = B.markdown({**report, **metadata})
        assert "| exact | bad | out of memory | - | - | - | " in md
        oom_row = next(line for line in md.splitlines() if "| exact | bad |" in line)
        assert oom_row.endswith("| - | - |")
        assert "| exact | good | " in md
        assert ("capped at 22 GiB" in md) == bool(metadata.get("max_gpu_mem_gb"))


@pytest.mark.parametrize("load_error", ["missing_voxel_size", "out_of_memory", None])
def test_bench_checks_surface_before_replacing_maps(monkeypatch, tmp_path, load_error):
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")
    loaded = surface()
    spec = fake_spec()
    if load_error == "missing_voxel_size":
        loaded.voxel_size_um = None
    elif load_error == "out_of_memory":
        def fail_read(*args, **kwargs):
            raise MemoryError("surface allocation failed")

        monkeypatch.setattr(type(loaded), "read", fail_read)

    def run():
        return B.bench_config(loaded, [spec], {spec.name: []}, dict(mode="exact"),
                              out, depths=[0], device="cpu")

    if load_error == "missing_voxel_size":
        with pytest.raises(ValueError, match="voxel size is unknown"):
            run()
    elif load_error == "out_of_memory":
        assert "out of memory loading the surface volume" in run()["error"]
    else:
        assert run()["readers"][spec.name]["maps"] == 1
        assert not marker.exists()
        return

    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("load_error", [FileNotFoundError("checkpoint is missing"), MemoryError("reader allocation")])
def test_bench_preserves_maps_if_no_reader_loads(tmp_path, load_error):
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")

    def fail_load(paths, device):
        raise load_error

    spec = fake_spec().with_options(load=fail_load)

    def run():
        return B.bench_config(surface(), [spec], {spec.name: []}, dict(mode="exact"),
                              out, depths=[0], device="cpu")

    if isinstance(load_error, MemoryError):
        reader = run()["readers"][spec.name]
        assert reader["oom"] and reader["maps"] == 0
    else:
        with pytest.raises(FileNotFoundError, match="checkpoint is missing"):
            run()
    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("depths", [[0], [100]])
def test_bench_preserves_previous_maps_when_no_new_maps_complete(monkeypatch, tmp_path, depths):
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")

    def fail_first(self, spec, module, depth, orientation):
        self.raw_path(spec, "reverse", depth).parent.mkdir(parents=True)
        self.raw_path(spec, "reverse", depth).write_bytes(b"incomplete map")
        raise MemoryError("first map allocation failed")

    monkeypatch.setattr(S.Sweep, "run_map", fail_first)
    spec = fake_spec()
    entry = B.bench_config(surface(), [spec], {spec.name: []}, dict(mode="exact"),
                           out, depths=depths, device="cpu")
    row = entry["readers"][spec.name]
    assert row["maps"] == 0
    assert row.get("oom", False) == (depths == [0])
    assert marker.read_bytes() == b"previous map"
    assert list(out.iterdir()) == [marker]
    assert list(tmp_path.iterdir()) == [out]


def test_bench_keeps_completed_maps_after_later_oom(monkeypatch, tmp_path):
    run_map = S.Sweep.run_map

    def fail_later(self, spec, module, depth, orientation):
        if depth == 1:
            raise RuntimeError("out of memory (test)")
        return run_map(self, spec, module, depth, orientation)

    monkeypatch.setattr(S.Sweep, "run_map", fail_later)
    spec = fake_spec()
    out = tmp_path / "b"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")
    entry = B.bench_config(surface(), [spec], {spec.name: None}, dict(mode="exact"),
                           out, depths=[0, 1, 100], device="cpu", profile=True)
    row = entry["readers"][spec.name]
    assert not marker.exists()
    assert list(out.rglob("*.tif"))
    assert list(tmp_path.iterdir()) == [out]
    assert row["maps"] == 1
    assert row["oom"] is True and row["error"] == "out of memory (test)"
    assert row["first_map_s"] == row["seconds_per_map"] > 0
    assert row["tiles_per_map"] == 24
    assert row["profile"]["maps"] == 1
    md = B.markdown(dict(surface="syn", shape=[11, 70, 101], depths=[0, 1, 100], configs=[entry]))
    assert "| exact | fake (out of memory after 1 map) |" in md
    assert "stage split per map" in md


@pytest.mark.parametrize("rerun", [False, True])
@pytest.mark.parametrize("failure", ["calibrate", "marker"])
def test_bench_discards_files_from_unfinished_map(monkeypatch, tmp_path, rerun, failure):
    out = tmp_path / "exact"
    if rerun:
        out.mkdir()
        (out / "previous.tiff").write_bytes(b"previous map")

    def fail_after_first(original):
        calls = 0

        def write(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise MemoryError("out of memory finishing the second map")
            return original(*args, **kwargs)

        return write

    if failure == "calibrate":
        monkeypatch.setattr(S.Sweep, "calibrate", fail_after_first(S.Sweep.calibrate))
    else:
        write_json = iox.write_json
        publish = fail_after_first(write_json)

        def write_marker(path, record):
            return write_json(path, record) if record.get("write_pending") else publish(path, record)

        monkeypatch.setattr(iox, "write_json", write_marker)

    spec = fake_spec()
    entry = B.bench_config(surface(), [spec], {spec.name: []}, dict(mode="exact"),
                           out, depths=[0, 1], device="cpu")
    row = entry["readers"][spec.name]
    assert row["maps"] == 1 and row["oom"]
    markers = list(out.rglob("*.json"))
    assert len(markers) == 1
    completed = json.loads(markers[0].read_text())
    assert {p.relative_to(out).as_posix() for p in out.rglob("*.tif")} == set(completed["files"].values())
    assert not (out / "previous.tiff").exists()


def test_bench_restores_previous_maps_if_publication_fails(monkeypatch, tmp_path):
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")
    rename = Path.rename

    def fail_publish(self, target):
        if self.name == "fresh":
            raise OSError("publication failed")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    spec = fake_spec()
    with pytest.raises(OSError, match="publication failed"):
        B.bench_config(surface(), [spec], {spec.name: []}, dict(mode="exact"),
                       out, depths=[0], device="cpu")

    assert marker.read_bytes() == b"previous map"
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize("failure", ["surface", "reader", "mixed", "skipped"])
def test_bench_cli_requires_a_recorded_map(monkeypatch, tmp_path, failure):
    def oom(*args, **kwargs):
        raise RuntimeError("out of memory (test)")

    good = fake_spec("good")
    bad = fake_spec("bad").with_options(load=oom)
    specs = [bad, good] if failure == "mixed" else [bad] if failure == "reader" else [good]
    if failure == "surface":
        monkeypatch.setattr(B, "Sweep", oom)
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: specs)
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None for spec in specs}, {}))
    status = cli.main(["bench", "synthetic", "--device", "cpu", "--no-download", "--out", str(tmp_path),
                       "--configs", "exact", "--depths", "100" if failure == "skipped" else "0"])

    report = json.loads((tmp_path / "bench.json").read_text())
    entry = report["configs"][0]
    if failure == "surface":
        assert "out of memory" in entry["error"]
    else:
        assert sum(reader["maps"] for reader in entry["readers"].values()) == (1 if failure == "mixed" else 0)
    assert (tmp_path / "bench.md").read_text().startswith("surface syn")
    assert status == (0 if failure == "mixed" else 1)


@pytest.mark.parametrize("report_name", ["bench.json", "bench.md"])
def test_bench_cli_rejects_report_directory_before_replacing_maps(monkeypatch, tmp_path, report_name):
    output = tmp_path / "bench"
    (output / report_name).mkdir(parents=True)
    previous = output / "exact" / "previous.tif"
    previous.parent.mkdir()
    tifffile.imwrite(previous, np.ones((2, 2), dtype=np.uint8))
    original = previous.read_bytes()

    spec = fake_spec()
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None}, {}))

    with pytest.raises(SystemExit, match="benchmark report destination is a directory") as error:
        cli.main(["bench", "synthetic", "--device", "cpu", "--no-download", "--out", str(output),
                  "--configs", "exact", "--depths", "0"])

    assert previous.is_file() and previous.read_bytes() == original
    assert not (output / ("bench.md" if report_name == "bench.json" else "bench.json")).exists()
    assert str(output / report_name) in str(error.value)


@pytest.mark.parametrize("input_kind", ["reference", "surface", "checkpoint", "reference_symlink", "reference_case"])
def test_bench_cli_preserves_inputs_at_report_destinations(monkeypatch, tmp_path, input_kind):
    output = tmp_path / "bench"
    previous = output / "exact" / "previous.tif"
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous map")
    alias = tmp_path / "alias"
    alias.symlink_to(output, target_is_directory=True)

    report_path = output / ("bench.json" if input_kind == "checkpoint" else "bench.md")
    timings = "fake\t0\t2\t0\n"
    report_path.write_text(timings)
    input_path = alias / report_path.name
    if input_kind == "reference_symlink":
        input_path = tmp_path / "reference.tsv"
        input_path.symlink_to(report_path)
    if input_kind == "reference_case":
        input_path = alias / report_path.name.upper()
        if not input_path.exists():
            pytest.skip("requires a case-insensitive output directory")

    spec = fake_spec()
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    checkpoints = [input_path] if input_kind == "checkpoint" else None
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: checkpoints}, {}))
    args = ["bench", str(input_path) if input_kind == "surface" else "synthetic", "--device", "cpu",
            "--no-download", "--out", str(output), "--configs", "exact", "--depths", "0"]
    if input_kind.startswith("reference"):
        args.extend(["--reference-tsv", str(input_path)])

    with pytest.raises(ValueError, match="benchmark report would replace"):
        cli.main(args)

    assert previous.read_bytes() == b"previous map"
    assert report_path.read_text() == timings


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to", "directory_symlink"])
def test_bench_cli_replaces_markdown_link_without_overwriting_its_target(monkeypatch, tmp_path, link):
    output = tmp_path / "bench"
    output.mkdir()
    reference = tmp_path / "reference.tsv"
    timings = "fake\t0\t2\t0\n"
    reference.write_text(timings)
    markdown = output / "bench.md"
    if link == "directory_symlink":
        markdown.symlink_to(tmp_path, target_is_directory=True)
    else:
        getattr(markdown, link)(reference)

    spec = fake_spec()
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None}, {}))
    assert cli.main(["bench", "synthetic", "--device", "cpu", "--no-download", "--out", str(output),
                     "--configs", "exact", "--depths", "0", "--reference-tsv", str(reference)]) == 0

    assert reference.read_text() == timings
    assert not markdown.is_symlink()
    assert markdown.read_text().startswith("surface syn")


def test_bench_cli_reports_tiff_decode_oom(monkeypatch, tmp_path):
    source = tmp_path / "surface.tiff"
    tifffile.imwrite(source, surface().layers, photometric="minisblack")
    out = tmp_path / "bench"
    args = ["bench", str(source), "--device", "cpu", "--no-download", "--out", str(out),
            "--configs", "exact", "--depths", "0", "--voxel-um", "9"]

    def decode_oom(*args, **kwargs):
        raise MemoryError("could not allocate TIFF buffer")

    with monkeypatch.context() as patch:
        patch.setattr(tifffile.TiffFile, "asarray", decode_oom)
        assert cli.main(args) == 1
    report = json.loads((out / "bench.json").read_text())
    assert report["surface"] == source.name and report["shape"] is None
    assert report["device"] == "cpu" and report["configs"] == []
    assert report["error"] == "out of memory preparing the surface volume: could not allocate TIFF buffer"
    assert report["error"] in (out / "bench.md").read_text()

    spec = fake_spec()
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None}, {}))
    assert cli.main(args) == 0
    report = json.loads((out / "bench.json").read_text())
    assert report["shape"] == list(surface().shape) and "error" not in report
    assert report["configs"][0]["readers"][spec.name]["maps"] == 1


def test_bench_cli_preserves_input_validation(tmp_path):
    source = tmp_path / "out of memory.tiff"
    tifffile.imwrite(source, surface().layers[0])
    out = tmp_path / "bench"
    with pytest.raises(ValueError, match="expected a multi-page"):
        cli.main(["bench", str(source), "--device", "cpu", "--no-download", "--out", str(out),
                  "--configs", "exact"])
    assert not out.exists()


def test_bench_reports_device(monkeypatch, tmp_path):
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": None}, {}))

    report = B.bench("synthetic", ["fake"], [0], [{"mode": "exact"}], str(tmp_path),
                     ckpt_dir="", download=False, device="cpu")

    assert report["configs"][0]["readers"]["fake"]["maps"] == 1
    assert report["device"] == "cpu"
    assert ", device cpu" in B.markdown(report).splitlines()[0]
    del report["device"]
    assert B.markdown(report).splitlines()[0] == "surface syn [11, 70, 101], depths [0]"


def test_bench_does_not_hide_other_errors(tmp_path):
    def broken(paths, device):
        raise ValueError("not a memory problem")

    with pytest.raises(ValueError):
        B.bench_config(surface(), [fake_spec("x").with_options(load=broken)], {"x": None},
                       dict(mode="exact"), tmp_path / "e", depths=[0], device="cpu")


def test_out_of_memory_detection():
    assert B.is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 1 GiB"))
    assert not B.is_out_of_memory(RuntimeError("shape mismatch"))
    assert not B.is_out_of_memory(RuntimeError(
        "DefaultCPUAllocator: can't allocate memory: you tried to allocate 4096 bytes. "
        "Error code 22 (Invalid argument)"
    ))
    assert not B.is_out_of_memory(RuntimeError("can't allocate memory for an unknown reason"))
    oom = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom is not None:
        assert B.is_out_of_memory(oom("allocator says no"))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_peaks_are_measured_on_cuda(tmp_path):
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",), mode="exact")
    sweep = S.Sweep(surface(), tmp_path / "g", cfg, device="cuda")
    spec = fake_spec()
    rec = sweep.run_map(spec, spec.load(None, sweep.device), 0, "reverse")
    assert rec.gpu_peak_allocated_mb > 0 and rec.gpu_peak_reserved_mb >= rec.gpu_peak_allocated_mb


@pytest.mark.parametrize(
    ("depths", "timings", "maps", "compare"),
    [
        ([0, 100], "fake\t0\t2\t0\nfake\t100\t200\t0\n", 2, False),
        ([0, 1], "fake\t0\t2\t0\nfake\t1\t200\t1\n", 4, False),
        *[
            ([0, 1], f"fake\t0\t2\t0\nfake\t1\t{seconds}\t0\n", 4, False)
            for seconds in ("NaN", "inf", "-inf", "0", "-2", "")
        ],
        ([0, 1, 1], "fake\t0\t2\t0\nfake\t1\t200\t0\n", 4, True),
        ([0, 1], "fake\t0\t2\t0\nfake\tbroken\t3\t0\nfake\t1\t200\t0\n", 4, True),
    ],
)
def test_bench_compares_reference_only_with_complete_depth_coverage(
    tmp_path, monkeypatch, depths, timings, maps, compare,
):
    spec = fake_spec()
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None}, {}))
    reference = tmp_path / "timings.tsv"
    reference.write_text(timings)
    report = B.bench("synthetic", [spec.name], depths, [{"mode": "exact"}], str(tmp_path / "out"),
                     ckpt_dir="", download=False, device="cpu", orientations=("reverse", "forward"),
                     reference_tsv=reference)
    row = report["configs"][0]["readers"][spec.name]
    assert row["maps"] == maps
    json.dumps(report, allow_nan=False)
    if compare:
        assert report["reference"][spec.name] == {"seconds_per_map": 50.5, "jobs": 2}
        assert row["speedup_vs_reference"] == round(50.5 / row["seconds_per_map"], 2)
    else:
        assert "speedup_vs_reference" not in row


def test_bench_duplicate_config_preserves_outputs(monkeypatch, tmp_path):
    out = tmp_path / "bench"
    out.mkdir()
    report = out / "bench.json"
    report.write_text("previous report")

    def unexpected_surface(*args, **kwargs):
        pytest.fail("duplicate configs must be rejected before opening the surface")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    with pytest.raises(ValueError, match="duplicate benchmark output directory.*exact"):
        cli.main(["bench", "synthetic", "--device", "cpu", "--out", str(out),
                  "--configs", "exact,exact"])

    assert list(out.iterdir()) == [report]
    assert report.read_text() == "previous report"


def test_bench_duplicate_implicit_label(tmp_path):
    out = tmp_path / "bench"
    configs = [dict(mode="fast"), dict(mode="exact", label="fast")]
    with pytest.raises(ValueError, match="duplicate benchmark output directory.*fast"):
        B.bench("unused.tiff", ["fake"], [0], configs, out,
                ckpt_dir=tmp_path, download=False, device="cpu")
    assert not out.exists()


@pytest.mark.parametrize("kind", ["root", "parent", "absolute"])
def test_bench_rejects_escaping_labels_before_replacing_maps(monkeypatch, tmp_path, kind):
    output = tmp_path / "bench"
    target = output if kind == "root" else tmp_path / "other"
    target.mkdir(parents=True)
    marker = target / "previous.tiff"
    marker.write_bytes(b"previous map")
    label = {"root": ".", "parent": "../other", "absolute": str(target)}[kind]

    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": []}, None))
    with pytest.raises(ValueError, match="benchmark label must be a relative subdirectory"):
        B.bench("fixture.tiff", ["fake"], [0], [dict(mode="exact", label=label)], output,
                ckpt_dir=tmp_path, download=False, device="cpu")

    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("alias", ["symlink", "case"])
def test_bench_rejects_aliased_output_before_opening_surface(monkeypatch, tmp_path, alias):
    output = tmp_path / "bench"
    primary = output / "primary"
    primary.mkdir(parents=True)
    previous_map = primary / "previous.tiff"
    previous_map.write_bytes(b"previous map")
    if alias == "symlink":
        label = "second"
        (output / label).symlink_to(primary, target_is_directory=True)
    else:
        label = "PRIMARY"
        if not (output / label).exists():
            pytest.skip("requires a case-insensitive filesystem")

    def unexpected_surface(*args, **kwargs):
        pytest.fail("aliased configs must be rejected before opening the surface")

    monkeypatch.setattr(B, "make_specs", lambda *args: [])
    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    configs = [dict(mode="exact", label="primary"), dict(mode="exact", label=label)]
    with pytest.raises(ValueError, match="duplicate benchmark output directory"):
        B.bench("unused.tiff", ["fake"], [0], configs, output,
                ckpt_dir=tmp_path, download=False, device="cpu")
    assert previous_map.read_bytes() == b"previous map"


@pytest.mark.parametrize("kind", ["file", "symlink", "dangling symlink"])
def test_bench_rejects_invalid_output_before_replacing_maps(monkeypatch, tmp_path, kind):
    exact = tmp_path / "exact"
    exact.mkdir()
    old_map = exact / "previous.tiff"
    old_map.write_bytes(b"previous map")
    fast = tmp_path / "fast"
    if kind == "file":
        fast.write_text("existing file")
    else:
        target = tmp_path / "target"
        if kind == "symlink":
            target.mkdir()
        fast.symlink_to(target, target_is_directory=True)

    def unexpected_surface(*args, **kwargs):
        pytest.fail("invalid outputs must be rejected before opening the surface")

    monkeypatch.setattr(B, "make_specs", lambda *args: [])
    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    with pytest.raises(ValueError, match="benchmark output must be a directory or absent"):
        B.bench("unused.tiff", ["fake"], [0], [dict(mode="exact"), dict(mode="fast")],
                tmp_path, ckpt_dir=tmp_path, download=False, device="cpu")
    assert old_map.read_bytes() == b"previous map"


@pytest.mark.parametrize("parent_kind", ["dangling", "relative dangling", "directory link", "missing"])
def test_bench_checks_output_parent_before_replacing_maps(monkeypatch, tmp_path, parent_kind):
    first = tmp_path / "first"
    first.mkdir()
    old_map = first / "previous.tiff"
    old_map.write_bytes(b"previous map")
    parent = tmp_path / "parent"
    target = tmp_path / "target"
    if parent_kind == "directory link":
        target.mkdir()
        parent.symlink_to(target, target_is_directory=True)
    elif parent_kind == "dangling":
        parent.symlink_to(target, target_is_directory=True)
    elif parent_kind == "relative dangling":
        parent.symlink_to("target/missing", target_is_directory=True)

    opened = []

    def open_surface(*args, **kwargs):
        opened.append(True)
        return surface()

    monkeypatch.setattr(B.iox, "open_surface", open_surface)
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": []}, None))
    configs = [dict(mode="exact", label="first"), dict(mode="fast", label="parent/nested/child")]

    def run():
        return B.bench("fixture.tiff", ["fake"], [0], configs, tmp_path,
                       ckpt_dir=tmp_path, download=False, device="cpu")

    if "dangling" in parent_kind:
        with pytest.raises(ValueError, match="benchmark output parent must resolve to a directory"):
            run()
        assert not opened
        assert old_map.read_bytes() == b"previous map"
        assert parent.is_symlink()
    else:
        assert [entry["readers"]["fake"]["maps"] for entry in run()["configs"]] == [1, 1]
        assert not old_map.exists()
        assert list(first.rglob("*.tif"))
        assert list((parent / "nested/child").rglob("*.tif"))


def test_bench_accepts_distinct_existing_output_directories(monkeypatch, tmp_path):
    first = tmp_path / "first"
    first.mkdir()
    second = tmp_path / "FIRST"
    if second.exists():
        second = tmp_path / "second"
    second.mkdir()

    class SurfaceOpened(Exception):
        pass

    def open_surface(*args, **kwargs):
        raise SurfaceOpened

    monkeypatch.setattr(B, "make_specs", lambda *args: [])
    monkeypatch.setattr(B.iox, "open_surface", open_surface)
    configs = [dict(mode="exact", label=path.name) for path in (first, second)]
    with pytest.raises(SurfaceOpened):
        B.bench("unused.tiff", ["fake"], [0], configs, tmp_path,
                ckpt_dir=tmp_path, download=False, device="cpu")


@pytest.mark.parametrize("labels", [("parent", "parent/child"), ("parent/child", "parent")])
def test_bench_rejects_nested_outputs_before_opening_surface(monkeypatch, tmp_path, labels):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("nested outputs must be rejected before opening the surface")

    monkeypatch.setattr(B, "make_specs", lambda *args: [])
    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    output = tmp_path / "bench"
    configs = [dict(mode="exact", label=label) for label in labels]
    with pytest.raises(ValueError, match="nested benchmark output directory"):
        B.bench("unused.tiff", ["fake"], [0], configs, output,
                ckpt_dir=tmp_path, download=False, device="cpu")
    assert not output.exists()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("chained", [False, True])
def test_bench_rejects_symlink_inside_another_output(monkeypatch, tmp_path, reverse, chained):
    output = tmp_path / "bench"
    primary = output / "primary"
    primary.mkdir(parents=True)
    external = tmp_path / "external"
    external.mkdir()
    linked = primary / "linked"
    linked.symlink_to(external, target_is_directory=True)
    marker = primary / "previous.tiff"
    marker.write_bytes(b"previous map")

    def unexpected_surface(*args, **kwargs):
        pytest.fail("overlapping outputs must be rejected before opening the surface")

    monkeypatch.setattr(B, "make_specs", lambda *args: [])
    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    alias = output / "alias"
    if chained:
        alias.symlink_to("primary/linked", target_is_directory=True)
    labels = ["primary", "alias/child" if chained else "primary/linked/child"]
    if reverse:
        labels.reverse()
    configs = [dict(mode="exact", label=label) for label in labels]
    with pytest.raises(ValueError, match="nested benchmark output directory"):
        B.bench("unused.tiff", ["fake"], [0], configs, output,
                ckpt_dir=tmp_path, download=False, device="cpu")
    assert linked.is_symlink()
    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("placement", ["inside", "chained", "separate"])
@pytest.mark.parametrize("single_config", [False, True])
def test_bench_cleanup_protects_surface(monkeypatch, tmp_path, placement, single_config):
    output = tmp_path / "bench"
    config = output / "exact"
    config.mkdir(parents=True)
    marker = config / "previous.tiff"
    marker.write_bytes(b"previous map")
    source = (config if placement == "inside" else tmp_path) / "surface.tiff"
    tifffile.imwrite(source, surface().read(), photometric="minisblack")
    original = source.read_bytes()
    argument = source
    if placement == "chained":
        (config / "linked.tiff").symlink_to(source)
        argument = tmp_path / "alias.tiff"
        argument.symlink_to("bench/exact/linked.tiff")

    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": []}, None))

    def run():
        if single_config:
            loaded = iox.open_surface(argument, voxel_size_um=9.0)
            return B.bench_config(loaded, [fake_spec()], {"fake": []}, dict(mode="exact"), config, depths=[0], device="cpu")
        return B.bench(str(argument), ["fake"], [0], [dict(mode="exact")], output,
                       ckpt_dir=tmp_path, download=False, device="cpu", voxel_um=9.0)["configs"][0]

    if placement == "separate":
        assert run()["readers"]["fake"]["maps"] == 1
        assert not marker.exists()
        assert list(config.rglob("*.tif"))
    else:
        with pytest.raises(ValueError, match="benchmark output directory would remove the input surface"):
            run()
        assert marker.read_bytes() == b"previous map"
    assert argument.read_bytes() == original


@pytest.mark.parametrize("placement", ["inside", "chained", "later", "separate", "single"])
def test_bench_cleanup_protects_checkpoints(monkeypatch, tmp_path, placement):
    output = tmp_path / "bench"
    first, later = output / "first", output / "later"
    first.mkdir(parents=True)
    later.mkdir()
    marker = first / "previous.tiff"
    marker.write_bytes(b"previous map")
    weights = first if placement in {"inside", "single"} else later if placement == "later" else tmp_path
    checkpoint = weights / "reader.pt"
    checkpoint.write_bytes(b"reader checkpoint")
    argument = checkpoint
    if placement == "chained":
        (first / "linked.pt").symlink_to(checkpoint)
        argument = tmp_path / "alias.pt"
        argument.symlink_to("bench/first/linked.pt")

    reader = fake_spec()

    def load(paths, device):
        assert Path(paths[0]).read_bytes() == b"reader checkpoint"
        return reader.load(paths, device)

    spec = reader.with_options(load=load)
    paths = {spec.name: [str(argument)]}
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: (paths, {}))
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())

    def run():
        if placement == "single":
            return B.bench_config(surface(), [spec], paths, dict(mode="exact"), first, depths=[0], device="cpu")
        return B.bench("unused.tiff", [spec.name], [0],
                       [dict(mode="exact", label="first"), dict(mode="exact", label="later")],
                       output, ckpt_dir=weights, download=False, device="cpu")

    if placement == "separate":
        result = run()
        assert [row["readers"][spec.name]["maps"] for row in result["configs"]] == [1, 1]
    else:
        with pytest.raises(ValueError, match="benchmark output directory would remove a reader checkpoint"):
            run()
        assert marker.read_bytes() == b"previous map"
    assert argument.read_bytes() == b"reader checkpoint"


@pytest.mark.parametrize("missing", ["first", "later", None])
def test_bench_config_checks_reader_mapping_before_cleanup(tmp_path, missing):
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")
    specs = [fake_spec("first"), fake_spec("later")]
    paths = {spec.name: [] for spec in specs if spec.name != missing}

    def run():
        return B.bench_config(surface(), specs, paths, dict(mode="exact"), out,
                              depths=[0], device="cpu")

    if missing is not None:
        with pytest.raises(KeyError) as exc:
            run()
        assert exc.value.args == (missing,)
        assert marker.read_bytes() == b"previous map"
    else:
        assert [row["maps"] for row in run()["readers"].values()] == [1, 1]
        assert not marker.exists()


@pytest.mark.parametrize("names", [("shared", "shared"), ("first", "second", "first")])
def test_bench_config_rejects_duplicate_reader_names_before_cleanup(tmp_path, names):
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")
    specs = [fake_spec(name) for name in names]
    paths = {name: [] for name in names}

    with pytest.raises(ValueError, match="duplicate reader names"):
        B.bench_config(surface(), specs, paths, dict(mode="exact"), out,
                       depths=[0], device="cpu")

    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("placement", ["inside", "chained", "separate"])
def test_bench_cleanup_protects_reference(monkeypatch, tmp_path, placement):
    output = tmp_path / "bench"
    first, later = output / "first", output / "later"
    first.mkdir(parents=True)
    later.mkdir()
    marker = first / "previous.tiff"
    marker.write_bytes(b"previous map")
    reference = (later if placement == "inside" else tmp_path) / "timings.tsv"
    timings = "fake\t0\t2\t0\n"
    reference.write_text(timings)
    if placement == "chained":
        (later / "linked.tsv").symlink_to(reference)
        reference = tmp_path / "alias.tsv"
        reference.symlink_to("bench/later/linked.tsv")

    spec = fake_spec()
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None}, {}))

    def run():
        return B.bench("synthetic", [spec.name], [0],
                       [dict(mode="exact", label="first"), dict(mode="exact", label="later")],
                       output, ckpt_dir="", download=False, device="cpu", reference_tsv=reference)

    if placement == "separate":
        report = run()
        assert report["reference"][spec.name] == {"seconds_per_map": 1.0, "jobs": 1}
        for config in report["configs"]:
            row = config["readers"][spec.name]
            assert row["speedup_vs_reference"] == round(1.0 / row["seconds_per_map"], 2)
    else:
        with pytest.raises(ValueError, match="benchmark output directory would remove the reference TSV"):
            run()
        assert marker.read_bytes() == b"previous map"
    assert reference.read_text() == timings


@pytest.mark.parametrize("labels, error", [
    (("first", "FIRST"), "duplicate"),
    (("first", "FIRST/child"), "nested"),
    (("first/child", "FIRST"), "nested"),
    (("first", "second"), None),
])
@pytest.mark.parametrize("symlinked_root", [False, True, "chain"])
def test_bench_preflights_future_outputs_with_symlinked_roots(monkeypatch, tmp_path, labels, error, symlinked_root):
    probe = tmp_path / "probe"
    probe.mkdir()
    case_insensitive = probe.with_name("PROBE").exists()
    if not case_insensitive:
        error = None

    def sweep(surface, out, cfg, *, device, profile, _borrow_surface):
        assert _borrow_surface
        out.mkdir(parents=True)
        (out / "map.tiff").write_text(str(out))
        return SimpleNamespace(device=device, load_seconds=0.0)

    monkeypatch.setattr(B, "make_specs", lambda *args: [])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({}, None))
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs:
                        SimpleNamespace(name="fixture", shape=(1, 1, 1)))
    monkeypatch.setattr(B, "Sweep", sweep)
    output = tmp_path / "bench"
    if symlinked_root:
        target = tmp_path / "target"
        target.mkdir()
        if symlinked_root == "chain":
            link = tmp_path / "link"
            link.symlink_to(target, target_is_directory=True)
            target = link
        output.symlink_to(target, target_is_directory=True)
    configs = [dict(mode="exact", label=label) for label in labels]

    def run():
        return B.bench("fixture.tiff", ["fake"], [0], configs, output,
                       ckpt_dir=tmp_path, download=False, device="cpu")

    if error:
        with pytest.raises(ValueError, match=f"{error} benchmark output directory"):
            run()
        assert not list(output.rglob("map.tiff"))
    else:
        assert len(run()["configs"]) == 2
        for label in labels:
            assert (output / label / "map.tiff").read_text() == str(output / label)


@pytest.mark.parametrize("configs", ["", ",,"])
def test_bench_cli_rejects_empty_configs(monkeypatch, tmp_path, configs):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("empty configs must be rejected before opening the surface")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    out = tmp_path / "bench"
    with pytest.raises(SystemExit, match="at least one benchmark configuration"):
        cli.main(["bench", "synthetic", "--device", "cpu", "--out", str(out),
                  "--configs", configs])
    assert not out.exists()


def test_bench_api_rejects_empty_configs(tmp_path):
    with pytest.raises(ValueError, match="at least one benchmark configuration"):
        B.bench("unused.tiff", ["fake"], [0], [], tmp_path / "bench",
                ckpt_dir=tmp_path, download=False, device="cpu")


def test_bench_cli_reports_unknown_config(tmp_path):
    out = tmp_path / "bench"
    with pytest.raises(SystemExit, match=r"unknown benchmark configuration 'fats'.*exact-fp32"):
        cli.main(["bench", "synthetic", "--out", str(out), "--configs", "exact,fats"])
    assert not out.exists()


@pytest.mark.parametrize("is_directory", [False, True])
def test_bench_reads_reference_before_preparing_inputs(monkeypatch, tmp_path, is_directory):
    reference = tmp_path / "timings.tsv"
    if is_directory:
        reference.mkdir()

    def unexpected_preparation(*args, **kwargs):
        pytest.fail("unreadable reference must be rejected before preparing inputs")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_preparation)
    monkeypatch.setattr(B, "resolve_checkpoints", unexpected_preparation)
    out = tmp_path / "bench"
    error = IsADirectoryError if is_directory else FileNotFoundError
    with pytest.raises(error) as exc:
        cli.main(["bench", "synthetic", "--device", "cpu", "--out", str(out),
                  "--configs", "exact", "--reference-tsv", str(reference)])

    assert Path(exc.value.filename) == reference
    assert not out.exists()


@pytest.mark.parametrize("selection", ["", ","])
@pytest.mark.parametrize(("option", "kind"), [("orientations", "orientation"), ("depths", "depth")])
def test_run_empty_selection_preserves_previous_manifest(monkeypatch, tmp_path, selection, option, kind):
    from inksweep import cli, runner

    def unexpected_open(*args, **kwargs):
        pytest.fail(f"opened the surface with no {kind} selection")

    monkeypatch.setattr(runner.iox, "open_surface", unexpected_open)
    manifest = tmp_path / "ink.json"
    manifest.write_text('{"previous": true}')
    with pytest.raises(ValueError, match=f"at least one {kind}"):
        cli.main(["run", "unused", "--out", str(tmp_path), "--readers", "fake",
                  "--no-ensemble", "--device", "cpu", f"--{option}={selection}"])
    assert manifest.read_text() == '{"previous": true}'


@pytest.mark.parametrize("readers, error, message", [
    ([], ValueError, "at least one sweep reader"),
    (["unknown-run-reader"], KeyError, "unknown reader"),
])
def test_run_validates_readers_before_preparing_surface(monkeypatch, tmp_path, readers, error, message):
    from inksweep import runner

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened the surface before validating readers")

    monkeypatch.setattr(runner.iox, "open_surface", unexpected_open)
    out = tmp_path / "run"
    with pytest.raises(error, match=message):
        runner.run("unused", str(out), readers, S.SweepConfig(depths=[0]), devices=["cpu"], download=False)
    assert not out.exists()


@pytest.mark.parametrize(("devices", "message"), [
    ([], "at least one sweep device"),
    (["cpu", "mps"], "same backend"),
    (["cuda:bad"], "invalid sweep device"),
    (["cuda:0", "cuda:0"], "duplicate CUDA sweep device"),
    (["cuda", "cuda:0"], "duplicate CUDA sweep device"),
])
def test_run_validates_devices_before_preparing_surface(monkeypatch, tmp_path, devices, message):
    from inksweep import runner

    def unexpected_setup(*args, **kwargs):
        pytest.fail("started preparing the sweep before validating devices")

    monkeypatch.setattr(runner, "make_specs", unexpected_setup)
    monkeypatch.setattr(runner.iox, "open_surface", unexpected_setup)
    monkeypatch.setattr(runner, "resolve_checkpoints", unexpected_setup)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match=message):
        runner.run("unused", str(out), ["fake"], S.SweepConfig(depths=[0]), devices=devices)
    assert not out.exists()


@pytest.mark.parametrize("devices", [["cuda:0", "cuda:1"], ["cuda", "cuda:1"]])
def test_run_dispatches_distinct_cuda_devices(monkeypatch, tmp_path, devices):
    from inksweep import runner

    class DispatchReached(Exception):
        pass

    def dispatch(*args, **kwargs):
        assert args[5] == devices
        raise DispatchReached

    def unexpected_cuda_init():
        pytest.fail("CUDA was initialized in the parent process")

    monkeypatch.setattr(torch.cuda, "current_device", unexpected_cuda_init)
    monkeypatch.setattr(runner, "make_specs", lambda *args: [])
    monkeypatch.setattr(runner.iox, "open_surface", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "resolve_checkpoints", lambda *args: ({}, {}))
    monkeypatch.setattr(runner, "run_parallel", dispatch)
    with pytest.raises(DispatchReached):
        runner.run("unused", str(tmp_path), ["fake"], S.SweepConfig(depths=[0]), devices=devices)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize(("option", "value"), [("max_gpu_mem_gb", 1), ("cuda_graphs", True)])
def test_run_rejects_cuda_options_on_other_backends(monkeypatch, tmp_path, device, option, value):
    from inksweep import runner

    def unexpected_prepare(*args, **kwargs):
        pytest.fail("prepared the surface before rejecting a CUDA-only option")

    monkeypatch.setattr(runner.iox, "open_surface", unexpected_prepare)
    monkeypatch.setattr(runner, "make_specs", lambda *args: [fake_spec()])
    cfg = S.SweepConfig(depths=[0], mode="fast", **{option: value})
    out = tmp_path / "run"
    with pytest.raises(ValueError, match=f"{option} requires a CUDA device"):
        runner.run("unused", str(out), ["fake"], cfg, devices=[device])
    assert not out.exists()


@pytest.mark.parametrize("selection", ["", ","])
def test_run_rejects_explicit_empty_cuda_device_list(monkeypatch, tmp_path, selection):
    from inksweep import cli, runner

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened the surface with an empty CUDA device list")

    monkeypatch.setattr(runner.iox, "open_surface", unexpected_open)
    manifest = tmp_path / "ink.json"
    manifest.write_text('{"previous": true}')
    with pytest.raises(ValueError, match="at least one sweep device"):
        cli.main(["run", "unused", "--out", str(tmp_path), "--readers", "fake",
                  "--no-ensemble", f"--gpus={selection}"])
    assert manifest.read_text() == '{"previous": true}'


@pytest.mark.parametrize(("orientations", "message"), [
    ("down", "orientation 'down'"),
    ("", "at least one orientation"),
    ("reverse,reverse", "duplicate sweep orientations"),
])
def test_bench_invalid_orientations_preserve_previous_maps(monkeypatch, tmp_path, orientations, message):
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": None}, {}))
    out = tmp_path / "bench"
    previous_map = out / "exact" / "previous.tiff"
    previous_map.parent.mkdir(parents=True)
    previous_map.write_bytes(b"previous map")

    try:
        with pytest.raises(ValueError, match=message):
            cli.main(["bench", "synthetic", "--device", "cpu", "--out", str(out),
                      "--configs", "exact", "--depths", "0", "--orientations", orientations])
    finally:
        assert previous_map.read_bytes() == b"previous map"


@pytest.mark.parametrize("readers", ["", " , , "])
def test_bench_cli_rejects_empty_readers(monkeypatch, tmp_path, readers):
    marker = tmp_path / "exact" / "previous.tiff"
    marker.parent.mkdir()
    marker.write_bytes(b"previous map")

    def unexpected_open(*args, **kwargs):
        pytest.fail("empty readers must be rejected before opening the surface")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_open)
    with pytest.raises(SystemExit, match="--readers requires at least one reader"):
        cli.main(["bench", "synthetic", "--out", str(tmp_path), "--readers", readers,
                  "--configs", "exact", "--device", "cpu", "--depths", "0"])
    assert marker.read_bytes() == b"previous map"
    assert not (tmp_path / "bench.json").exists()


def test_bench_api_rejects_empty_readers(monkeypatch, tmp_path):
    def unexpected_open(*args, **kwargs):
        pytest.fail("empty readers must be rejected before opening the surface")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_open)
    with pytest.raises(ValueError, match="at least one benchmark reader is required"):
        B.bench("synthetic", [], [0], [{"mode": "exact"}], str(tmp_path),
                    ckpt_dir=str(tmp_path), device="cpu")


@pytest.mark.parametrize("entry_point", ["api", "cli"])
def test_bench_rejects_duplicate_readers_before_opening_surface(monkeypatch, tmp_path, entry_point):
    marker = tmp_path / "exact" / "previous.tiff"
    marker.parent.mkdir()
    marker.write_bytes(b"previous map")

    def unexpected_open(*args, **kwargs):
        pytest.fail("duplicate readers must be rejected before opening the surface")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_open)
    with pytest.raises(ValueError, match="duplicate benchmark reader: 'fake'"):
        if entry_point == "api":
            B.bench("synthetic", ["fake", "other", "fake"], [0], [{"mode": "exact"}],
                    str(tmp_path), ckpt_dir=str(tmp_path), device="cpu")
        else:
            cli.main(["bench", "synthetic", "--out", str(tmp_path), "--readers", "fake,other, fake",
                      "--configs", "exact", "--device", "cpu", "--depths", "0"])
    assert marker.read_bytes() == b"previous map"
    assert not (tmp_path / "bench.json").exists()


def test_bench_rejects_unknown_reader_before_opening_surface(monkeypatch, tmp_path):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("opened surface with an unknown reader")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    with pytest.raises(KeyError, match="unknown reader 'misspelled'"):
        B.bench("synthetic", ["misspelled"], [0], [{"mode": "exact"}],
                str(tmp_path / "bench"), ckpt_dir=str(tmp_path), download=False)
    assert not (tmp_path / "bench").exists()


def test_bench_resolves_plugin_reader(monkeypatch, tmp_path):
    plugin = tmp_path / "reader.py"
    plugin.write_text("from test_memory import fake_spec\nREADER = fake_spec('local')\n")
    monkeypatch.setattr(B.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(B, "resolve_checkpoints", lambda specs, *_: ({s.name: None for s in specs}, {}))
    report = B.bench("synthetic", ["local"], [0], [{"mode": "exact"}], str(tmp_path / "bench"),
                     ckpt_dir=str(tmp_path), download=False, device="cpu", plugins=[str(plugin)])
    assert report["configs"][0]["readers"]["local"]["maps"] == 1


@pytest.mark.parametrize("phase", ["1", "0,1,2", "-1,0", "0,foo"])
def test_bench_cli_rejects_invalid_phase_before_loading_surface(monkeypatch, tmp_path, phase):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("opened the surface with an invalid phase")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    marker = tmp_path / "exact" / "previous.tiff"
    marker.parent.mkdir()
    marker.write_bytes(b"previous map")
    with pytest.raises((SystemExit, ValueError), match="two nonnegative integers"):
        cli.main(["bench", "synthetic", "--device", "cpu", "--out", str(tmp_path),
                  "--configs", "exact", "--phase=" + phase])
    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("phases", [(), ((1,),), ((0, 1, 2),), ((-1, 0),), ((0, 1.5),)])
def test_bench_config_rejects_invalid_phases_before_replacing_maps(tmp_path, phases):
    marker = tmp_path / "previous.tiff"
    marker.write_bytes(b"previous map")
    try:
        with pytest.raises(ValueError, match="at least one phase|two nonnegative integers"):
            B.bench_config(surface(), [fake_spec()], {"fake": None}, {"mode": "exact"}, tmp_path,
                           depths=[0], phases=phases, device="cpu")
    finally:
        assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("entry_point", ["cli", "bench", "config"])
def test_bench_rejects_empty_depths_before_preparation(monkeypatch, tmp_path, entry_point):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("opened the surface with no depths")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    marker = tmp_path / "exact" / "previous.tiff"
    marker.parent.mkdir()
    marker.write_bytes(b"previous map")
    try:
        with pytest.raises((SystemExit, ValueError), match="at least one depth"):
            if entry_point == "cli":
                cli.main(["bench", "synthetic", "--readers", "fake", "--device", "cpu",
                          "--out", str(tmp_path), "--configs", "exact", "--depths", ","])
            elif entry_point == "bench":
                B.bench("synthetic", ["fake"], [], [{"mode": "exact"}], tmp_path, ckpt_dir=tmp_path, device="cpu")
            else:
                B.bench_config(surface(), [fake_spec()], {"fake": None}, {"mode": "exact"},
                               marker.parent, depths=[], device="cpu")
    finally:
        assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize(("config", "message"), [
    ({"mode": "invalid"}, "mode must be exact or fast"),
    ({"mode": "fast", "precision": "invalid"}, "precision must be"),
    ({"mode": "fast", "batch": -1}, "batch must be nonnegative"),
])
def test_bench_validates_all_configs_before_opening_surface(monkeypatch, tmp_path, config, message):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("opened the surface before validating every configuration")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    marker = tmp_path / "exact" / "previous.tiff"
    marker.parent.mkdir()
    marker.write_bytes(b"previous map")

    with pytest.raises(ValueError, match=message):
        B.bench("synthetic", ["hecate"], [0], [{"mode": "exact"}, config],
                str(tmp_path), ckpt_dir=str(tmp_path), device="cpu", download=False)

    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("entry_point", ["bench", "bench_config"])
def test_bench_rejects_invalid_device_before_preparation(monkeypatch, tmp_path, entry_point):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("opened the surface before checking the device")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")

    try:
        with pytest.raises(RuntimeError, match="device type"):
            if entry_point == "bench":
                B.bench("synthetic", ["hecate"], [0], [{"mode": "exact"}], str(tmp_path),
                        ckpt_dir=str(tmp_path), device="mpz", download=False)
            else:
                B.bench_config(surface(), [fake_spec()], {"fake": None}, {"mode": "exact"},
                               out, depths=[0], device="mpz")
    finally:
        assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("entry_point", ["cli", "bench_config"])
def test_bench_rejects_negative_batch_before_preparation(monkeypatch, tmp_path, entry_point):
    def unexpected_surface(*args, **kwargs):
        pytest.fail("opened the surface with a negative batch")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    out = tmp_path / "exact"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")

    try:
        with pytest.raises(ValueError, match="batch must be nonnegative"):
            if entry_point == "cli":
                cli.main(["bench", "synthetic", "--readers", "hecate", "--device", "cpu",
                          "--out", str(tmp_path), "--configs", "exact", "--batch", "-1"])
            else:
                B.bench_config(surface(), [fake_spec()], {"fake": None}, {"mode": "exact", "batch": -1},
                               out, depths=[0], device="cpu")
    finally:
        assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
])
def test_run_manifest_keeps_resumed_maps(monkeypatch, tmp_path, parallel, device):
    from queue import Queue

    from inksweep import runner

    spec = fake_spec()
    cfg = S.SweepConfig(depths=[0, 1], orientations=("reverse",))
    monkeypatch.setattr(runner.iox, "open_surface", lambda *args, **kwargs: surface())
    monkeypatch.setattr(runner, "make_specs", lambda *args: [spec])
    checkpoint = tmp_path / "weights.txt"
    checkpoint.write_text("weights A")
    monkeypatch.setattr(runner, "software", lambda: {})

    def run_worker(factory, surface_args, out, cfg, checkpoints, devices, phase_mask, *, parent_surface, **kwargs):
        assert parent_surface.shape == surface().shape
        jobs, results = Queue(), Queue()
        for job in S.plan_jobs([spec], cfg):
            jobs.put(job)
        jobs.put(None)
        S._worker(0, devices[0], surface_args, out, cfg, factory, checkpoints, jobs, results, phase_mask, **kwargs)
        records = []
        while not results.empty():
            kind, payload = results.get()
            if kind == "error":
                raise RuntimeError(payload)
            if kind == "ok":
                records.append(payload)
        return records

    devices = [device, device] if parallel else [device]
    if parallel:
        monkeypatch.setattr(runner, "run_parallel", run_worker)

    def run():
        return runner.run("synthetic", str(tmp_path), ["fake"], cfg, devices=devices,
                          explicit_checkpoints={"fake": [str(checkpoint)]})

    fresh = run()
    assert fresh["timings"]["per_reader"]["fake"]["maps"] == 2
    sweep = S.Sweep(surface(), tmp_path, cfg, device=device)
    retained = sweep.map_path(spec, "reading", 0)
    saved = retained.read_bytes()

    resumed = run()
    assert sorted(record["depth"] for record in resumed["maps"]) == [0, 1]
    assert resumed["timings"]["per_reader"] == {}
    assert all(record["resumed"] for record in resumed["maps"])
    assert sweep.run_reader(spec, None) == []

    sweep.map_path(spec, "reading", 1).unlink()
    partial = run()
    stored = json.loads((tmp_path / "ink.json").read_text())
    assert sorted(record["depth"] for record in stored["maps"]) == [0, 1]
    assert [record["depth"] for record in stored["maps"] if record.get("resumed")] == [0]
    assert partial["timings"]["per_reader"]["fake"]["maps"] == 1
    assert all((tmp_path / record["files"]["map"]).is_file() for record in stored["maps"])
    assert retained.read_bytes() == saved

    moved = checkpoint.with_name("same-weights.txt")
    checkpoint.rename(moved)
    checkpoint = moved
    assert all(record["resumed"] for record in run()["maps"])

    marker = sweep.done_path(spec, "reading", 0)
    marker_data = json.loads(marker.read_text())
    marker_data.pop("checkpoint_hashes", None)
    marker.write_text(json.dumps(marker_data))
    upgraded = run()
    assert upgraded["timings"]["per_reader"]["fake"]["maps"] == 1
    saved_marker = marker.read_bytes()

    manifest = tmp_path / "ink.json"
    manifest.unlink()
    checkpoint.write_text("weights B")
    with pytest.raises(RuntimeError, match="made with different checkpoints"):
        run()
    assert not manifest.exists()
    assert marker.read_bytes() == saved_marker
    assert retained.read_bytes() == saved


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("when", ["hash", "before_load", "load"])
def test_reject_changed_checkpoint(monkeypatch, tmp_path, cached, when):
    import pickle

    from inksweep import runner

    ck = runner.ck
    path = tmp_path / "weights"
    path.write_bytes(b"first")
    pin = ck.Checkpoint("test", "unused", ck.sha256_file(path), path.name)
    monkeypatch.setitem(ck.REGISTRY, pin.key, pin)
    spec = fake_spec().with_options(checkpoints=[pin.key])
    explicit = None if cached else {spec.name: [str(path)]}
    original_hash = ck.sha256_file

    def hash_file(filename):
        digest = original_hash(filename)
        if when == "hash":
            path.write_bytes(b"other")
        return digest

    def load(files, device):
        assert when == "load"
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"other")
        replacement.replace(path)
        return spec.load(files, device)

    monkeypatch.setattr(ck, "sha256_file", hash_file)
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        paths, records = runner.resolve_checkpoints([spec], str(tmp_path), False, explicit)
        assert when != "hash"
        if when == "before_load":
            path.write_bytes(b"other")
        files = pickle.loads(pickle.dumps(paths[spec.name]))  # as sent to a spawned worker
        sweep = S.Sweep(surface(), tmp_path, S.SweepConfig(depths=[0]), device="cpu",
                        checkpoint_hashes={spec.name: [records[spec.name][0]["sha256"]]})
        sweep.run_reader(spec.with_options(load=load), files)
    assert not list(tmp_path.rglob("*.tif"))
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("change", ["replace", "mutate", "clear"])
def test_sweep_snapshots_checkpoint_hashes(tmp_path, change):
    spec = fake_spec()
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",))
    original = ["a" * 64, "b" * 64]
    updated = ["a" * 64, "c" * 64]
    hashes = {spec.name: original.copy()}
    sweep = S.Sweep(surface(), tmp_path, cfg, device="cpu", checkpoint_hashes=hashes)
    if change == "replace":
        hashes[spec.name] = updated
    elif change == "mutate":
        hashes[spec.name][1] = updated[1]
    else:
        hashes.clear()
    assert len(sweep.run_reader(spec, None)) == 1

    retry = S.Sweep(surface(), tmp_path, cfg, device="cpu", checkpoint_hashes={spec.name: original})
    assert retry.run_reader(spec, None) == []
    other = S.Sweep(surface(), tmp_path, cfg, device="cpu", checkpoint_hashes={spec.name: updated})
    with pytest.raises(RuntimeError, match="different checkpoints"):
        other.run_reader(spec, None)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
@pytest.mark.parametrize("voxel_um", [9.0, 13.5])
def test_sweep_snapshots_caller_layers_for_resume(tmp_path, device, voxel_um):
    spec = fake_spec().with_options(voxel_size_um=voxel_um)
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",), mode="exact", verify_output_hashes=True)
    source = surface()
    sweep = S.Sweep(source, tmp_path, cfg, device=device)
    source.layers.fill(0)
    assert len(sweep.run_reader(spec, None)) == 1

    # A retry with the original input trusts the digest recorded at construction.
    retry = S.Sweep(surface(), tmp_path, cfg, device=device)
    assert retry.run_reader(spec, None) == []
    cold = S.Sweep(surface(), tmp_path / "cold", cfg, device=device)
    assert len(cold.run_reader(spec, None)) == 1
    for actual, expected in ((retry.raw_path, cold.raw_path), (retry.map_path, cold.map_path)):
        np.testing.assert_array_equal(iox.read_tif(actual(spec, "reading", 0)),
                                      iox.read_tif(expected(spec, "reading", 0)))


@pytest.mark.parametrize("layout", ["view", "readonly", "tensor", "fortran", "uint16", "tiff"])
def test_sweep_snapshots_only_shared_layers(tmp_path, monkeypatch, layout):
    source = surface()
    if layout == "view":
        source.layers = source.layers[1:-1]
    elif layout == "readonly":
        source.layers = source.layers.view()
        source.layers.flags.writeable = False
    elif layout == "tensor":
        source.layers = torch.from_numpy(source.layers)
    elif layout == "fortran":
        source.layers = np.asfortranarray(source.layers)
    elif layout == "uint16":
        source.layers = source.layers.astype(np.uint16) << 8
    else:
        path = tmp_path / "volume.tif"
        tifffile.imwrite(path, source.layers, photometric="minisblack")
        source = iox.open_surface(path, voxel_size_um=9.0)
    data = source.read()
    monkeypatch.setattr(source, "read", lambda: data)
    sweep = S.Sweep(source, tmp_path, S.SweepConfig(depths=[0]), device="cpu")
    np.testing.assert_array_equal(sweep.vol_cpu, data)
    assert not np.shares_memory(sweep.vol_cpu, source.layers)
    assert np.shares_memory(sweep.vol_cpu, data) == (layout in ("fortran", "uint16"))


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
@pytest.mark.parametrize("change", ["pixels", "voxel_size", "legacy"])
def test_resume_verifies_surface_inputs(tmp_path, change, device):
    spec = fake_spec()
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",))
    source = surface()
    initial = S.Sweep(source, tmp_path, cfg, device=device)
    assert initial.run_reader(spec, None)[0].tiles == 24
    path = initial.map_path(spec, "reading", 0)
    marker = initial.done_path(spec, "reading", 0)

    updated = surface()
    if change == "legacy":
        record = json.loads(marker.read_text())
        record.pop("surface_digest", None)
        marker.write_text(json.dumps(record))
        assert len(S.Sweep(updated, tmp_path, cfg, device=device).run_reader(spec, None)) == 1
        assert S.Sweep(updated, tmp_path, cfg, device=device).run_reader(spec, None) == []
    else:
        saved_map, saved_marker = path.read_bytes(), marker.read_bytes()
        if change == "pixels":
            updated.layers[:] = 0
        else:
            updated.voxel_size_um = 10.0
        with pytest.raises(RuntimeError, match="made with a different surface"):
            S.Sweep(updated, tmp_path, cfg, device=device).run_reader(spec, None)
        assert path.read_bytes() == saved_map
        assert marker.read_bytes() == saved_marker


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
@pytest.mark.parametrize("worker", [False, True])
def test_resume_verifies_phase_selection_mask(monkeypatch, tmp_path, device, worker):
    from queue import Queue

    spec = fake_spec()
    source = surface()
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",),
                        phases=((0, 0), (8, 12)), phase_merge="select")
    mask = np.zeros((source.height, source.width), dtype=bool)
    initial = S.Sweep(source, tmp_path, cfg, device=device, phase_mask=mask)
    path = initial.map_path(spec, "reading", 0)
    marker = initial.done_path(spec, "reading", 0)
    monkeypatch.setattr(S.iox, "open_surface", lambda **kwargs: source)

    def run(selection):
        if not worker:
            records = []
            sweep = S.Sweep(source, tmp_path, cfg, device=device, phase_mask=selection)
            sweep.run_reader(spec, None, on_map=lambda rec: records.append({"tiles": rec.tiles}),
                             on_resume=records.append)
            return records[0]
        jobs, results = Queue(), Queue()
        jobs.put(S.plan_jobs([spec], cfg)[0])
        jobs.put(None)
        S._worker(0, device, {}, str(tmp_path), cfg, lambda: [spec], {"fake": None}, jobs, results, selection)
        kind, record = results.get_nowait()
        if kind == "error":
            rank, detail = record
            assert rank == 0
            raise RuntimeError(detail)
        assert kind == "ok"
        return record

    assert run(mask)["tiles"] == 24
    assert run(np.asfortranarray(mask, dtype=np.uint8))["resumed"]
    saved_map, saved_marker = path.read_bytes(), marker.read_bytes()
    with pytest.raises(RuntimeError, match="made with a different phase selection mask"):
        run(~mask)
    assert path.read_bytes() == saved_map
    assert marker.read_bytes() == saved_marker

    legacy = json.loads(saved_marker)
    legacy.pop("phase_mask_digest")
    marker.write_text(json.dumps(legacy))
    assert not run(mask).get("resumed")
    assert run(mask)["resumed"]
    assert path.read_bytes() == saved_map


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple MPS")
@pytest.mark.parametrize("initial_device,other_device", [("cpu", "mps"), ("mps", "cpu")])
@pytest.mark.parametrize("worker", [False, True])
def test_resume_rejects_different_backend(monkeypatch, tmp_path, initial_device, other_device, worker):
    from queue import Queue

    spec = fake_spec()
    source = surface()
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",), precision="fp16")
    monkeypatch.setattr(S.iox, "open_surface", lambda **kwargs: source)

    def run(device):
        if not worker:
            records = []
            sweep = S.Sweep(source, tmp_path, cfg, device=device)
            sweep.run_reader(spec, None, on_map=lambda rec: records.append({"tiles": rec.tiles}),
                             on_resume=records.append)
            return records[0]
        jobs, results = Queue(), Queue()
        jobs.put(S.plan_jobs([spec], cfg)[0])
        jobs.put(None)
        S._worker(0, device, {}, str(tmp_path), cfg, lambda: [spec], {"fake": None}, jobs, results, None)
        kind, record = results.get_nowait()
        if kind == "error":
            rank, detail = record
            assert rank == 0
            raise RuntimeError(detail)
        assert kind == "ok"
        return record

    assert run(initial_device)["tiles"] == 24
    assert run(initial_device)["resumed"]
    files = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(RuntimeError, match=rf"made on backend '{initial_device}', requested '{other_device}'"):
        run(other_device)
    assert files == {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}


def test_worker_skips_out_of_range_depth_without_loading_reader(monkeypatch, tmp_path):
    from queue import Queue

    def unexpected_load(paths, device):
        pytest.fail("loaded the reader for a depth outside the stack")

    spec = fake_spec().with_options(load=unexpected_load)
    monkeypatch.setattr(S.iox, "open_surface", lambda **kwargs: surface())
    cfg = S.SweepConfig(depths=[100], orientations=("reverse",))
    jobs, results = Queue(), Queue()
    jobs.put(S.plan_jobs([spec], cfg)[0])
    jobs.put(None)
    S._worker(0, "cpu", {}, str(tmp_path), cfg, lambda: [spec], {"fake": None}, jobs, results, None)
    kind, record = results.get_nowait()
    assert kind == "ok"
    assert record["skipped"] == "window outside the stack"
    assert results.get_nowait() == ("done", 0)


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("entry_point", ["bench", "bench_config"])
@pytest.mark.parametrize("option", ["cuda_graphs", "max_gpu_mem_gb"])
def test_benchmark_rejects_cuda_options_before_preparation(monkeypatch, tmp_path, device, entry_point, option):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires MPS")

    spec = fake_spec()
    open_calls = []

    def open_surface(*args, **kwargs):
        open_calls.append(args)
        return surface()

    monkeypatch.setattr(B.iox, "open_surface", open_surface)
    monkeypatch.setattr(B, "make_specs", lambda *args: [spec])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({spec.name: None}, {}))
    out = tmp_path / "fast"
    out.mkdir()
    marker = out / "previous.tiff"
    marker.write_bytes(b"previous map")
    config = {"mode": "fast"}
    options = {}
    if option == "cuda_graphs":
        config[option] = True
    else:
        options[option] = 1

    with pytest.raises(ValueError, match=f"{option} requires a CUDA device"):
        if entry_point == "bench":
            B.bench("synthetic", [spec.name], [0], [{"mode": "exact"}, config],
                    str(tmp_path), ckpt_dir=str(tmp_path), device=device, **options)
        else:
            B.bench_config(surface(), [spec], {spec.name: None}, config, out,
                           depths=[0], device=device, **options)

    assert not open_calls
    assert not (tmp_path / "exact").exists()
    assert marker.read_bytes() == b"previous map"


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize(("option", "value"), [("cuda_graphs", True), ("max_gpu_mem_gb", 1)])
def test_sweep_rejects_cuda_options_before_reading_surface(monkeypatch, tmp_path, device, option, value):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("requires MPS")

    volume = surface()
    original_read = volume.read
    read_calls = []

    def read(*args, **kwargs):
        read_calls.append(True)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(volume, "read", read)
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",), mode="fast", **{option: value})
    out = tmp_path / "sweep"
    with pytest.raises(ValueError, match=f"{option} requires a CUDA device"):
        S.Sweep(volume, out, cfg, device=torch.device(device))

    assert not read_calls
    assert not out.exists()



@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("missing", [True, False])
def test_select_sweep_validates_mask_before_reading_surface(tmp_path, monkeypatch, device, missing):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")
    source = surface()
    cfg = S.SweepConfig(depths=[0], phases=((0, 0), (8, 12)), phase_merge="select")
    mask = None if missing else np.zeros((1, 1), dtype=bool)

    def unexpected_surface_read():
        pytest.fail("read the surface before validating the phase mask")

    monkeypatch.setattr(source, "read", unexpected_surface_read)
    with pytest.raises(ValueError, match="select merge needs a phase mask of the render shape"):
        S.Sweep(source, tmp_path, cfg, device=device, phase_mask=mask)


@pytest.mark.parametrize("value", [0, -1, True, np.bool_(True), np.nan, np.inf, -np.inf, 10**500])
def test_sweep_checks_voxel_size_before_surface_read(tmp_path, monkeypatch, value):
    source = surface()
    source.voxel_size_um = value
    monkeypatch.setattr(source, "read", lambda: pytest.fail("read an invalid surface"))
    with pytest.raises(ValueError, match="voxel size"):
        S.Sweep(source, tmp_path, S.SweepConfig(depths=[0]), device="cpu")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, complex(0, np.nan), "0", b"0"])
def test_select_checks_mask_values_before_surface_read(tmp_path, monkeypatch, value):
    source = surface()
    cfg = S.SweepConfig(depths=[0], phases=((0, 0), (8, 12)), phase_merge="select")
    mask = np.zeros((source.height, source.width), dtype=type(value))
    mask[0, 0] = value
    monkeypatch.setattr(source, "read", lambda: pytest.fail("read before checking mask values"))
    with pytest.raises(ValueError, match="phase mask"):
        S.Sweep(source, tmp_path, cfg, device="cpu", phase_mask=mask)


@pytest.mark.parametrize("hidden", [0, 255, np.nan])
def test_select_rejects_masked_pixels_before_surface_read(tmp_path, monkeypatch, hidden):
    source = surface()
    cfg = S.SweepConfig(depths=[0], phases=((0, 0), (8, 12)), phase_merge="select")
    labels = np.ma.zeros((source.height, source.width), dtype=type(hidden))
    labels[0, 0] = hidden
    labels[0, 0] = np.ma.masked
    monkeypatch.setattr(source, "read", lambda: pytest.fail("read before checking masked pixels"))
    with pytest.raises(ValueError, match="phase mask.*masked"):
        S.Sweep(source, tmp_path, cfg, device="cpu", phase_mask=labels)


def test_resume_accepts_equivalent_boolean_mask_bytes(tmp_path):
    source = surface()
    cfg = S.SweepConfig(depths=[0], orientations=("reverse",),
                        phases=((0, 0), (8, 12)), phase_merge="select")
    labels = np.zeros((source.height, source.width), dtype=np.uint8)
    labels[::2, ::3] = 255
    spec = fake_spec()
    first = S.Sweep(source, tmp_path, cfg, device="cpu", phase_mask=labels != 0)
    first.run_reader(spec, None)

    # A bool view of a byte mask need not store True as 1.
    labels.setflags(write=False)
    retry = S.Sweep(source, tmp_path, cfg, device="cpu", phase_mask=labels.view(bool))
    resumed = []
    retry.run_reader(spec, None, on_resume=resumed.append)
    assert len(resumed) == 1
    assert labels[0, 0] == 255


@pytest.mark.parametrize("wrapped", [False, True])
def test_select_snapshots_numeric_mask_in_render_order(tmp_path, wrapped):
    source = surface()
    cfg = S.SweepConfig(depths=[0], phases=((0, 0), (8, 12)), phase_merge="select")
    mask = np.zeros((source.height, source.width), dtype=np.float32, order="F")
    mask[::2, ::3] = -0.5
    expected = mask != 0
    if wrapped:
        mask = np.ma.array(mask, mask=False)
    sweep = S.Sweep(source, tmp_path, cfg, device="cpu", phase_mask=mask)
    mask.fill(0)
    assert sweep.phase_mask.flags.c_contiguous
    np.testing.assert_array_equal(sweep.phase_mask, expected)


@pytest.mark.parametrize("merge", ["none", "mean"])
def test_sweep_rejects_unused_phase_mask(tmp_path, monkeypatch, merge):
    source = surface()
    phases = ((0, 0),) if merge == "none" else ((0, 0), (8, 12))
    cfg = S.SweepConfig(depths=[0], phases=phases, phase_merge=merge)
    mask = np.zeros((source.height, source.width), dtype=bool)
    monkeypatch.setattr(source, "read", lambda: pytest.fail("read the surface"))
    with pytest.raises(ValueError, match="phase mask.*select"):
        S.Sweep(source, tmp_path, cfg, device="cpu", phase_mask=mask)


@pytest.mark.parametrize("args", [[], ["--phase", "0,0", "--phase", "8,12", "--phase-merge", "mean"]])
def test_run_rejects_unused_phase_mask_before_opening_surface(tmp_path, monkeypatch, args):
    from inksweep import runner

    monkeypatch.setattr(runner, "make_specs", lambda *a: [fake_spec()])
    monkeypatch.setattr(iox, "open_surface", lambda *a, **kw: pytest.fail("opened the surface"))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="phase mask.*select"):
        cli.main(["run", "surface.tif", "--out", str(out), "--readers", "fake", "--device", "cpu",
                  "--no-download", "--no-ensemble", "--phase-mask", "npy:mask.npy", *args])
    assert not out.exists()


@pytest.mark.parametrize("mask_spec", [None, "wrong-shape.tif"])
def test_select_runner_validates_mask_before_resolving_checkpoints(tmp_path, monkeypatch, mask_spec):
    from inksweep import runner

    cfg = S.SweepConfig(depths=[0], phases=((0, 0), (8, 12)), phase_merge="select")
    surface_loads = []

    def open_surface(*args, **kwargs):
        surface_loads.append(True)
        return surface()

    def unexpected_checkpoint_resolution(*args, **kwargs):
        pytest.fail("resolved checkpoints before validating the phase mask")

    monkeypatch.setattr(runner, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(iox, "open_surface", open_surface)
    monkeypatch.setattr(runner, "resolve_checkpoints", unexpected_checkpoint_resolution)
    if mask_spec is not None:
        mask_path = tmp_path / mask_spec
        tifffile.imwrite(mask_path, np.ones((2, 2), dtype=np.uint8))
        mask_spec = f"tif:{mask_path}"

    with pytest.raises(ValueError, match="phase mask"):
        runner.run("surface.tif", str(tmp_path / "out"), ["fake"], cfg,
                   devices=["cpu"], phase_mask_spec=mask_spec)
    assert surface_loads == ([] if mask_spec is None else [True])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("names", [("fake", "FAKE"), ("fake", "other")])
@pytest.mark.parametrize("rerun", [False, True])
def test_bench_preflights_reader_output_aliases(tmp_path, names, rerun):
    probe = tmp_path / names[0]
    probe.mkdir()
    aliases = (tmp_path / names[1]).exists()
    probe.rmdir()

    out = tmp_path / "exact"
    previous = out / "previous.tiff"
    if rerun:
        out.mkdir()
        previous.write_bytes(b"previous map")

    loads = []

    def record_load(spec):
        def load(paths, device):
            loads.append(spec.name)
            return spec.load(paths, device)

        return spec.with_options(load=load)

    specs = [record_load(fake_spec(name)) for name in names]

    def run():
        return B.bench_config(surface(), specs, {name: [] for name in names}, dict(mode="exact"),
                              out, depths=[0], device="cpu")

    if aliases:
        with pytest.raises(ValueError, match="aliased benchmark reader output"):
            run()
        assert loads == []
        if rerun:
            assert previous.read_bytes() == b"previous map"
        else:
            assert not out.exists()
    else:
        assert [row["maps"] for row in run()["readers"].values()] == [1, 1]
        assert loads == list(names)
        assert len(list(out.rglob("*.json"))) == 2


@pytest.mark.parametrize("label", ["bench.json", "bench.md/nested"])
def test_bench_rejects_report_collision_before_replacing_maps(monkeypatch, tmp_path, label):
    exact = tmp_path / "exact"
    exact.mkdir()
    previous = exact / "previous.tiff"
    previous.write_bytes(b"previous map")

    def unexpected_surface(*args, **kwargs):
        pytest.fail("conflicting report paths must be rejected before opening the surface")

    monkeypatch.setattr(B.iox, "open_surface", unexpected_surface)
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    with pytest.raises(ValueError, match="benchmark report would replace a configuration directory"):
        B.bench("synthetic", ["fake"], [0], [dict(mode="exact"), dict(mode="exact", label=label)],
                tmp_path, ckpt_dir=tmp_path, device="cpu",
                report_paths=(tmp_path / "bench.json", tmp_path / "bench.md"))
    assert previous.read_bytes() == b"previous map"


@pytest.mark.parametrize(("label", "report_name"), [
    ("BENCH.JSON", "bench.json"),
    ("BENCH.MD/nested", "bench.md"),
    ("café", "cafe\u0301"),
    ("café/nested", "cafe\u0301"),
])
@pytest.mark.parametrize("rerun", [False, True])
def test_bench_preflights_future_report_alias(monkeypatch, tmp_path, label, report_name, rerun):
    probe = tmp_path / "probe"
    (probe / Path(label).parts[0]).mkdir(parents=True)
    aliases = (probe / report_name).is_dir()
    output = tmp_path / "out"
    previous = output / "exact" / "previous.tiff"
    if rerun:
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"previous map")

    loads = []

    def open_surface(*args, **kwargs):
        loads.append(True)
        return surface()

    monkeypatch.setattr(B.iox, "open_surface", open_surface)
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": []}, {}))

    def run():
        return B.bench("synthetic", ["fake"], [0],
                       [dict(mode="exact"), dict(mode="exact", label=label)],
                       output, ckpt_dir=tmp_path, device="cpu",
                       report_paths=(output / report_name,))

    if aliases:
        with pytest.raises(ValueError, match="benchmark report would replace a configuration directory"):
            run()
        assert loads == []
        if rerun:
            assert previous.read_bytes() == b"previous map"
        else:
            assert not output.exists()
    else:
        assert [entry["readers"]["fake"]["maps"] for entry in run()["configs"]] == [1, 1]
        assert (output / label).is_dir()
        assert not (output / report_name).exists()


@pytest.mark.parametrize(("labels", "error"), [
    (("future", "FUTURE"), "duplicate"),
    (("group/future", "GROUP/FUTURE"), "duplicate"),
    (("future", "FUTURE/child"), "nested"),
    (("FUTURE/child", "future"), "nested"),
])
@pytest.mark.parametrize("rerun", [False, True])
def test_bench_preflights_future_output_alias(monkeypatch, tmp_path, labels, error, rerun):
    (tmp_path / "case-probe").mkdir()
    aliases = (tmp_path / "CASE-PROBE").is_dir()
    output = tmp_path / "out"
    previous = output / "exact" / "previous.tiff"
    if rerun:
        previous.parent.mkdir(parents=True)
        previous.write_bytes(b"previous map")

    loads = []

    def open_surface(*args, **kwargs):
        loads.append(True)
        return surface()

    monkeypatch.setattr(B.iox, "open_surface", open_surface)
    monkeypatch.setattr(B, "make_specs", lambda *args: [fake_spec()])
    monkeypatch.setattr(B, "resolve_checkpoints", lambda *args: ({"fake": []}, {}))

    def run():
        configs = [dict(mode="exact", label=label) for label in ("exact", *labels)]
        return B.bench("synthetic", ["fake"], [0], configs, output, ckpt_dir=tmp_path, device="cpu")

    if aliases:
        with pytest.raises(ValueError, match=f"{error} benchmark output directory"):
            run()
        assert loads == []
        if rerun:
            assert previous.read_bytes() == b"previous map"
        else:
            assert not output.exists()
    else:
        assert [entry["readers"]["fake"]["maps"] for entry in run()["configs"]] == [1, 1, 1]
        assert all(list((output / label).rglob("*.tif")) for label in labels)
