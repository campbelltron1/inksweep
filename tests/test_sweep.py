"""The sweep engine on synthetic data with a tiny deterministic reader, against a transcription of villa's tiling.

The reference functions below re-implement, independently of the engine, what villa ``infer`` does for one map:
schedule the sliding grid, skip all-zero raw patches, add ``probability * weight`` patch by patch in grid order into
float32 sums, divide where the weight exceeds 1e-6, clip. Tile phases are reproduced by physically padding the volume
(``pad_render.py``) and cropping (``merge_tile_phase.py``).
"""
import json

import numpy as np
import pytest
import torch
from torch import nn

from inksweep import io as iox
from inksweep.readers.spec import ReaderSpec
from inksweep.sweep import MapRecord, Sweep, SweepConfig
from inksweep.tiling import hann_window, inside_mask_positions, sliding_positions, v8in_coverage, \
    v8in_gaussian_window, window_indices

W_LAYERS, TILE, STRIDE = 5, 32, 16


class DepthWeighted(nn.Module):
    """Logits = depth-weighted mean of the input (asymmetric in depth, so orientation matters)."""

    def __init__(self, depth):
        super().__init__()
        self.register_buffer("w", torch.arange(1, depth + 1, dtype=torch.float32))

    def forward(self, x):                              # x [B, 1, Z, p, p]
        w = self.w.view(1, 1, -1, 1, 1)
        return ((x * w).sum(2) / self.w.sum() - 0.4) * 6.0


def fake_spec(grid="sliding", blend="hann", stitch="threshold", zero_empty=False, min_weight=1e-6,
              calibration="identity", storage=None, batched=True):
    def pre(stack):
        if stack.ndim == 3:
            return (stack.to(torch.float32) / 255.0)[None]
        return (stack.to(torch.float32) / 255.0)[:, None]

    return ReaderSpec(name="fake", window_layers=W_LAYERS, voxel_size_um=9.0, tile=TILE, stride=STRIDE,
                      load=lambda paths, device: DepthWeighted(W_LAYERS).to(device).eval(),
                      preprocess=pre, forward=lambda m, x: m(x), postprocess=lambda lg: lg.float().sigmoid(),
                      batched=batched, blend=blend, grid=grid, stitch=stitch, min_weight=min_weight,
                      zero_empty_columns=zero_empty, calibration=calibration, reference_storage=storage,
                      reference_batch=3)


def synthetic_volume(seed=0, n=11, h=70, w=101):
    rng = np.random.default_rng(seed)
    vol = rng.integers(1, 255, size=(n, h, w), dtype=np.uint8)
    vol[:, :, :12] = 0                                 # an empty margin: skipped tiles
    vol[:, 50:, 80:] = 0
    return vol


def surface_of(vol):
    return iox.SurfaceVolume(path=None, name="syn", layers=vol, kind="mem", voxel_size_um=9.0)


def tile_probability(model, stack_u8):
    """One tile through the fake reader, batch of one (the engine batches; the model is batch-independent)."""
    x = (torch.from_numpy(stack_u8).float() / 255.0)[None, None]
    with torch.inference_mode():
        return model(x).float().sigmoid()[0, 0].numpy()


def villa_reference_map(vol, d, orientation, pad=(0, 0)):
    """villa-style map for one depth on the (physically padded) volume, cropped back to the render grid."""
    pr, pc = pad
    n, h, w = vol.shape
    padded = np.zeros((n, h + pr, w + pc), np.uint8)
    padded[:, pr:, pc:] = vol
    idx = window_indices(n, d, W_LAYERS, orientation)
    win = padded[idx]
    hh, ww = win.shape[1:]
    model = DepthWeighted(W_LAYERS).eval()
    wmap = hann_window(TILE).numpy()
    prob_sum = np.zeros((hh, ww), np.float32)
    weight_sum = np.zeros((hh, ww), np.float32)
    for y0 in sliding_positions(hh, TILE, STRIDE):
        for x0 in sliding_positions(ww, TILE, STRIDE):
            patch = np.zeros((W_LAYERS, TILE, TILE), np.uint8)
            src = win[:, y0:y0 + TILE, x0:x0 + TILE]
            patch[:, :src.shape[1], :src.shape[2]] = src
            if not patch.any():
                continue
            prob = tile_probability(model, patch)
            vh, vw = min(TILE, hh - y0), min(TILE, ww - x0)
            prob_sum[y0:y0 + vh, x0:x0 + vw] += prob[:vh, :vw] * wmap[:vh, :vw]
            weight_sum[y0:y0 + vh, x0:x0 + vw] += wmap[:vh, :vw]
    out = np.zeros_like(prob_sum)
    np.divide(prob_sum, weight_sum, out=out, where=weight_sum > 1e-6)
    np.clip(out, 0, 1, out=out)
    return out[pr:, pc:]


def run_one(tmp_path, vol, spec, cfg, d, orientation, phase_mask=None, sub="out"):
    sweep = Sweep(surface_of(vol), tmp_path / sub, cfg, device="cpu", phase_mask=phase_mask)
    module = spec.load(None, sweep.device)
    rec = sweep.run_map(spec, module, d, orientation)
    raw = iox.read_tif(tmp_path / sub / rec.files["raw"])
    contract = iox.read_tif(tmp_path / sub / rec.files["map"])
    return raw, contract, rec


@pytest.mark.parametrize("d", [-2, 0, 3])
@pytest.mark.parametrize("orientation", ["forward", "reverse"])
def test_exact_map_equals_villa_reference(tmp_path, d, orientation):
    vol = synthetic_volume()
    cfg = SweepConfig(depths=[d], orientations=(orientation,), reading=orientation, mode="exact")
    raw, contract, rec = run_one(tmp_path, vol, fake_spec(), cfg, d, orientation)
    ref = villa_reference_map(vol, d, orientation)
    assert raw.shape == vol.shape[1:]
    assert np.array_equal(raw, ref)
    assert np.array_equal(contract, ref)               # identity calibration, no storage emulation
    assert rec.tiles > 0


@pytest.mark.parametrize("stitch", ["threshold", "clamp", "count"])
def test_phase_map_reuses_blend_buffer(tmp_path, monkeypatch, stitch):
    spec = fake_spec(stitch=stitch)
    vol = synthetic_volume()
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    model = spec.load(None, sweep.device)
    zeros = torch.zeros
    buffers = []

    def track(*args, **kwargs):
        t = zeros(*args, **kwargs)
        if t.shape == vol.shape[1:] and t.dtype == torch.float32:
            buffers.append(t)
        return t

    monkeypatch.setattr(torch, "zeros", track)
    result, n = sweep.phase_map(spec, model, 0, "reverse", (0, 0), 0, model, 3)
    assert n > 0
    assert any(result.data_ptr() == t.data_ptr() for t in buffers)


@pytest.mark.parametrize("empty", [False, True])
def test_small_phase_map_releases_tile_padding(tmp_path, empty):
    vol = synthetic_volume(h=9, w=18)
    if empty:
        vol.fill(0)
    spec = fake_spec()
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0], mode="exact"), device="cpu")
    model = spec.load(None, sweep.device)
    result, n = sweep.phase_map(spec, model, 0, "reverse", (0, 0), 0, model, 3)
    assert n == (0 if empty else 1)
    assert result.untyped_storage().nbytes() == result.numel() * result.element_size()
    np.testing.assert_array_equal(result.numpy(), villa_reference_map(vol, 0, "reverse"))


def test_releases_tile_group_before_preprocessing_next(tmp_path):
    import weakref

    spec = fake_spec()
    preprocess = spec.preprocess
    groups = []

    def track(tiles):
        assert not groups or groups[-1]() is None
        inputs = preprocess(tiles)
        groups.append(weakref.ref(inputs))
        return inputs

    spec.preprocess = track
    cfg = SweepConfig(depths=[0], group_bytes=1)  # one batch per group
    vol = synthetic_volume()
    raw, _, _ = run_one(tmp_path, vol, spec, cfg, 0, "reverse")
    assert len(groups) > 1
    np.testing.assert_array_equal(raw, villa_reference_map(vol, 0, "reverse"))


@pytest.mark.parametrize("layers", [0, 1, 11])
def test_cpu_occupancy_reuses_reduction_buffer(tmp_path, monkeypatch, layers):
    vol = np.zeros((layers, 16, 16), dtype=np.uint8)
    if layers:
        vol[-1] = np.arange(256, dtype=np.uint8).reshape(16, 16)
    original = vol.copy()
    reduced = []
    amax = torch.Tensor.amax

    def track(t, *args, **kwargs):
        result = amax(t, *args, **kwargs)
        reduced.append(result.data_ptr())
        return result

    monkeypatch.setattr(torch.Tensor, "amax", track)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    if layers:
        assert reduced == [sweep.occupancy.data_ptr()]
    assert sweep.occupancy.dtype == torch.bool
    assert sweep.occupancy.numpy().tobytes() == original.any(axis=0).tobytes()
    sweep.occupancy.logical_not_()
    np.testing.assert_array_equal(vol, original)


def test_occupancy_is_boolean_across_all_layers(tmp_path):
    vol = np.zeros((11, 16, 16), dtype=np.uint8)
    vol[0] = np.arange(256, dtype=np.uint8).reshape(16, 16)
    vol[-1, 0, 1] = 1
    vol[0, 0, 1] = 0
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    assert sweep.occupancy.dtype == torch.bool
    np.testing.assert_array_equal(sweep.occupancy.numpy(), (vol != 0).any(axis=0))


@pytest.mark.parametrize("orientation", ["forward", "reverse"])
@pytest.mark.parametrize("pad", [(3, 0), (0, 7), (3, 7)])
def test_padded_native_canvas_skips_intermediate_window(tmp_path, monkeypatch, orientation, pad):
    vol = synthetic_volume()
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[1]), device="cpu")
    layers = window_indices(len(vol), 1, W_LAYERS, orientation)
    expected = np.pad(vol[layers], ((0, 0), (pad[0], 0), (pad[1], 0)))

    def reject_gather(*args, **kwargs):
        pytest.fail("gathering the window before padding allocates a second canvas")

    monkeypatch.setattr(torch.Tensor, "index_select", reject_gather)
    result = sweep.canvas(fake_spec(), 1, orientation, pad)
    assert result.is_contiguous()
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_reverse_resampled_canvas_reuses_window(tmp_path, monkeypatch, mode):
    from dataclasses import replace

    from inksweep import sweep as engine

    cfg = SweepConfig(depths=[0], mode=mode, resample_threads=1)
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    spec = replace(fake_spec(), voxel_size_um=12.0)
    pad = (8, 20)
    forward = sweep.canvas(spec, 0, "forward", pad)
    name = "resample_window_cpu" if mode == "exact" else "resample_window_gpu"
    resample = getattr(engine, name)
    windows = []

    def record(*args, **kwargs):
        result = resample(*args, **kwargs)
        windows.append(torch.as_tensor(result))
        return result

    monkeypatch.setattr(engine, name, record)
    reverse = sweep.canvas(spec, 0, "reverse", pad)
    assert torch.equal(reverse, forward.flip(0))
    assert reverse.data_ptr() == windows[0].data_ptr()


def test_orientation_changes_the_map(tmp_path):
    vol = synthetic_volume(1)
    cfg = SweepConfig(depths=[0], orientations=("forward", "reverse"), mode="exact")
    f, _, _ = run_one(tmp_path, vol, fake_spec(), cfg, 0, "forward", sub="f")
    r, _, _ = run_one(tmp_path, vol, fake_spec(), cfg, 0, "reverse", sub="r")
    assert not np.array_equal(f, r)
    assert np.array_equal(r, villa_reference_map(vol, 0, "reverse"))


def test_two_phase_mean_without_stack(tmp_path, monkeypatch):
    cfg = SweepConfig(depths=[0], phases=((0, 0), (1, 2)), phase_merge="mean")
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    a = torch.linspace(0, 1, 35).reshape(5, 7)
    b = torch.linspace(1, 0, 54).reshape(6, 9)[1:, 2:]
    originals = [a.clone(), b.clone()]
    expected = torch.stack(originals).mean(0)

    def unexpected_stack(*args, **kwargs):
        pytest.fail("two phases should only allocate the output map")

    monkeypatch.setattr(torch, "stack", unexpected_stack)
    result = sweep.merge(fake_spec(), [a, b])
    assert torch.equal(result, expected)
    assert torch.equal(a, originals[0]) and torch.equal(b, originals[1])


def test_virtual_padding_equals_physical_padding(tmp_path):
    vol = synthetic_volume(2)
    pad = (8, 20)
    mask = np.zeros(vol.shape[1:], bool)
    mask[:, :50] = True                                 # left half from the padded phase
    cfg = SweepConfig(depths=[1], orientations=("reverse",), phases=((0, 0), pad), phase_merge="select",
                      mode="exact", need_masks=False)
    raw, _, _ = run_one(tmp_path, vol, fake_spec(), cfg, 1, "reverse", phase_mask=mask)
    plain = villa_reference_map(vol, 1, "reverse")
    padded = villa_reference_map(vol, 1, "reverse", pad)
    assert np.array_equal(raw, np.where(mask, padded, plain))


def test_need_masks_change_no_taken_pixel(tmp_path):
    vol = synthetic_volume(3)
    mask = np.zeros(vol.shape[1:], bool)
    mask[30:38, 40:50] = True                          # small: most padded-phase tiles are not needed
    base = dict(depths=[0], orientations=("reverse",), phases=((0, 0), (8, 20)), phase_merge="select", mode="exact")
    full, _, r_full = run_one(tmp_path, vol, fake_spec(), SweepConfig(**base, need_masks=False), 0, "reverse",
                              phase_mask=mask, sub="full")
    need, _, r_need = run_one(tmp_path, vol, fake_spec(), SweepConfig(**base, need_masks=True), 0, "reverse",
                              phase_mask=mask, sub="need")
    assert np.array_equal(full, need)
    assert r_need.tiles < r_full.tiles


def test_fast_mode_close_to_exact(tmp_path):
    vol = synthetic_volume(4)
    e, _, _ = run_one(tmp_path, vol, fake_spec(), SweepConfig(depths=[0], orientations=("reverse",), mode="exact"),
                      0, "reverse", sub="e")
    f, _, _ = run_one(tmp_path, vol, fake_spec(), SweepConfig(depths=[0], orientations=("reverse",), mode="fast",
                                                              precision="fp32", batch=7), 0, "reverse", sub="f")
    assert np.abs(e - f).max() < 1e-5


def test_unbatched_plugin_contract(tmp_path):
    vol = synthetic_volume(5)
    cfg = SweepConfig(depths=[0], orientations=("reverse",), mode="exact")
    a, _, _ = run_one(tmp_path, vol, fake_spec(batched=False), cfg, 0, "reverse", sub="u")
    assert np.array_equal(a, villa_reference_map(vol, 0, "reverse"))


def test_zero_empty_columns_and_threshold(tmp_path):
    vol = synthetic_volume(6)
    vol[:, 20:30, 40:60] = 0                            # a hole inside covered tiles
    cfg = SweepConfig(depths=[0], orientations=("reverse",), mode="exact")
    raw, _, _ = run_one(tmp_path, vol, fake_spec(zero_empty=True, min_weight=0.0), cfg, 0, "reverse")
    win = vol[window_indices(vol.shape[0], 0, W_LAYERS)]
    support = win.any(0)
    assert (raw[~support] == 0).all() and (raw[support] > 0).all()


def test_v8in_grid_and_count_stitching(tmp_path):
    vol = synthetic_volume(7)
    cfg = SweepConfig(depths=[0], orientations=("reverse",), mode="exact")
    spec_fix = fake_spec(grid="inside_mask", blend="v8in_gaussian", min_weight=0.0)
    spec_bug = fake_spec(grid="inside_mask", blend="v8in_gaussian", stitch="count", min_weight=0.0)
    fixed, _, _ = run_one(tmp_path, vol, spec_fix, cfg, 0, "reverse", sub="fix")
    bug, _, _ = run_one(tmp_path, vol, spec_bug, cfg, 0, "reverse", sub="bug")
    # transcription of ink8um.predict_stack (count += 1, the released code) for the same tiles
    win = vol[window_indices(vol.shape[0], 0, W_LAYERS, "reverse")]
    pts = inside_mask_positions(v8in_coverage(win.max(0)), TILE, STRIDE)
    blend = v8in_gaussian_window(TILE).numpy()
    model = DepthWeighted(W_LAYERS).eval()
    num = np.zeros(win.shape[1:], np.float32)
    count = np.zeros_like(num)
    wsum = np.zeros_like(num)
    for y, x in pts:
        p = tile_probability(model, win[:, y:y + TILE, x:x + TILE])
        num[y:y + TILE, x:x + TILE] += p * blend
        count[y:y + TILE, x:x + TILE] += 1.0
        wsum[y:y + TILE, x:x + TILE] += blend
    ref_bug = np.clip(np.divide(num, count, out=np.zeros_like(num), where=count != 0), 0, 1)
    ref_fix = np.clip(np.divide(num, wsum, out=np.zeros_like(num), where=wsum != 0), 0, 1)
    assert np.array_equal(bug, ref_bug)
    assert np.array_equal(fixed, ref_fix)


def test_label_smoothing_calibration_and_storage_emulation(tmp_path):
    vol = synthetic_volume(8)
    cfg = SweepConfig(depths=[0], orientations=("reverse",), mode="exact", reference_storage=True)
    raw, contract, _ = run_one(tmp_path, vol, fake_spec(calibration="label_smoothing_0.5", storage="u8_floor"), cfg,
                               0, "reverse")
    v = (np.clip(raw, 0, 1) * np.float32(255)).astype(np.uint8)        # villa: trunc(255 p)
    ref = np.clip((v.astype(np.float32) - 64.0) / 128.0, 0, 1)         # ensemble_maps.py read_map
    assert np.array_equal(contract, ref)
    cfg2 = SweepConfig(depths=[0], orientations=("reverse",), mode="exact", reference_storage=False)
    raw2, contract2, _ = run_one(tmp_path, vol, fake_spec(calibration="label_smoothing_0.5", storage="u8_floor"),
                                 cfg2, 0, "reverse", sub="noemu")
    assert np.allclose(contract2, np.clip((raw2 - 0.25) / 0.5, 0, 1), atol=1e-7)


def test_resume_markers_and_digest(tmp_path):
    vol = synthetic_volume(9)
    cfg = SweepConfig(depths=[0, 1], orientations=("reverse",), mode="exact")
    sweep = Sweep(surface_of(vol), tmp_path / "res", cfg, device="cpu")
    spec = fake_spec()
    recs = sweep.run_reader(spec, None)
    assert len([r for r in recs if not r.skipped]) == 2
    assert sweep.run_reader(spec, None) == []           # everything done
    other = SweepConfig(depths=[0, 1], orientations=("reverse",), mode="fast")
    with pytest.raises(RuntimeError):
        Sweep(surface_of(vol), tmp_path / "res", other, device="cpu").run_reader(spec, None)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
@pytest.mark.parametrize("artifact", ["raw", "phase"])
def test_resume_regenerates_missing_requested_artifact(tmp_path, device, artifact):
    surf = surface_of(synthetic_volume(9))
    spec = fake_spec()
    phases = ((0, 0), (4, 4)) if artifact == "phase" else ((0, 0),)
    merge = "mean" if len(phases) > 1 else "none"
    initial = SweepConfig(depths=[0], orientations=("reverse",), phases=phases, phase_merge=merge, keep_raw=False)
    sweep = Sweep(surf, tmp_path, initial, device=device)
    assert len(sweep.run_reader(spec, None)) == 1
    assert sweep.run_reader(spec, None) == []
    saved_map = iox.read_tif(sweep.map_path(spec, "reading", 0))

    requested = SweepConfig(depths=[0], orientations=("reverse",), phases=phases, phase_merge=merge,
                            keep_raw=artifact == "raw", keep_phases=artifact == "phase")
    resumed = Sweep(surf, tmp_path, requested, device=device)
    paths = ([resumed.raw_path(spec, "reading", 0, pad) for pad in phases]
             if artifact == "phase" else [resumed.raw_path(spec, "reading", 0)])
    assert all(not path.exists() for path in paths)
    assert len(resumed.run_reader(spec, None)) == 1
    assert all(path.is_file() for path in paths)
    assert np.array_equal(iox.read_tif(resumed.map_path(spec, "reading", 0)), saved_map)
    assert resumed.run_reader(spec, None) == []

    paths[-1].unlink()
    assert len(resumed.run_reader(spec, None)) == 1
    assert all(path.is_file() for path in paths)
    assert resumed.run_reader(spec, None) == []


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
def test_resume_rejects_reversed_reading_orientation(tmp_path, device):
    surf = surface_of(synthetic_volume(9))
    spec = fake_spec()
    original = SweepConfig(depths=[0], orientations=("reverse",), reading="reverse")
    first = Sweep(surf, tmp_path / "original", original, device=device)
    assert first.run_reader(spec, None)[0].orientation == "reverse"
    assert first.run_reader(spec, None) == []
    old_map = first.map_path(spec, "reading", 0)
    saved = old_map.read_bytes()

    changed = SweepConfig(depths=[0], orientations=("forward",), reading="forward")
    with pytest.raises(RuntimeError, match="made for orientation 'reverse'"):
        Sweep(surf, first.out, changed, device=device).run_reader(spec, None)
    assert old_map.read_bytes() == saved

    fresh = Sweep(surf, tmp_path / "fresh", changed, device=device)
    assert fresh.run_reader(spec, None)[0].orientation == "forward"
    assert not np.array_equal(iox.read_tif(fresh.map_path(spec, "reading", 0)), iox.read_tif(old_map))


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
def test_sweep_orientation_override_validated_before_writing(tmp_path, device):
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, SweepConfig(depths=[0]), device=device)
    spec = fake_spec()
    for orientations, message in [
        ((), "at least one orientation"),
        (("reverse", "reverse"), "duplicate sweep orientations"),
        (("reverse", "invalid"), "orientation 'invalid'"),
    ]:
        with pytest.raises(ValueError, match=message):
            sweep.run_reader(spec, None, orientations=orientations)
        assert not list(tmp_path.rglob("*.tif"))

    records = sweep.run_reader(spec, None, orientations=("reverse", "forward"))
    assert [record.orientation for record in records] == ["reverse", "forward"]
    assert [record.tiles for record in records] == [24, 24]
    assert all(sweep.map_path(spec, side, 0).is_file() for side in ("reading", "blind"))


def test_sweep_config_rejects_empty_depths():
    with pytest.raises(ValueError, match="at least one depth"):
        SweepConfig(depths=[]).validate()


def test_sweep_reader_rejects_empty_depth_override(tmp_path):
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, SweepConfig(depths=[0]), device="cpu")
    with pytest.raises(ValueError, match="at least one depth"):
        sweep.run_reader(fake_spec(), None, depths=[])
    assert not list(tmp_path.rglob("*.tif"))


def test_sweep_config_rejects_duplicate_orientations():
    cfg = SweepConfig(depths=[0], orientations=("reverse", "reverse"))
    with pytest.raises(ValueError, match="duplicate sweep orientations"):
        cfg.validate()


class CountingDepthWeighted(DepthWeighted):
    """Records the batch size of every forward pass."""

    def __init__(self, depth):
        super().__init__(depth)
        self.batches = []

    def forward(self, x):
        self.batches.append(int(x.shape[0]))
        return super().forward(x)


def reference_batch_sizes(vol, d, orientation, batch):
    """villa: schedule blocks with data in any layer (level-0 occupancy), batch them, drop window-empty tiles."""
    n, h, w = vol.shape
    occ = (vol != 0).any(0)
    win = vol[window_indices(n, d, W_LAYERS, orientation)]
    blocks = [(y, x) for y in sliding_positions(h, TILE, STRIDE) for x in sliding_positions(w, TILE, STRIDE)
              if occ[y:y + TILE, x:x + TILE].any()]
    sizes = []
    for i in range(0, len(blocks), batch):
        k = sum(1 for (y, x) in blocks[i:i + batch] if win[:, y:y + TILE, x:x + TILE].any())
        if k:
            sizes.append(k)
    return sizes


@pytest.mark.parametrize("mode", ["exact", "fast"])
@pytest.mark.parametrize("size", [-1, 0])
def test_reject_nonpositive_reader_batch(tmp_path, mode, size):
    spec = fake_spec()
    if mode == "exact":
        spec.reference_batch = size
    else:
        spec.options["fast_batch"] = size
    cfg = SweepConfig(depths=[0], orientations=("reverse",), mode=mode)
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    with pytest.raises(ValueError, match="batch size must be positive"):
        sweep.run_reader(spec, None)
    assert not sweep.done_path(spec, "reading", 0).exists()
    assert not sweep.map_path(spec, "reading", 0).exists()

    # An explicit batch overrides the reader default.
    cfg.batch = 2
    assert sweep.run_reader(spec, None)[0].tiles > 0
    assert sweep.run_reader(spec, None) == []


def test_exact_mode_keeps_reference_batch_composition(tmp_path):
    vol = synthetic_volume(10)
    vol[3:, 34:70, 60:101] = 0                          # data only in layers 0-2: scheduled, but the d=0 window
                                                        # (layers 3-7) of tiles (38, 64) and (38, 69) is empty
    cfg = SweepConfig(depths=[0], orientations=("reverse",), mode="exact")
    spec = fake_spec()
    model = CountingDepthWeighted(W_LAYERS)
    sweep = Sweep(surface_of(vol), tmp_path / "bc", cfg, device="cpu")
    sweep.run_map(spec, model, 0, "reverse")
    assert model.batches == reference_batch_sizes(vol, 0, "reverse", spec.reference_batch)
    fast = SweepConfig(depths=[0], orientations=("reverse",), mode="fast", precision="fp32", batch=5)
    model2 = CountingDepthWeighted(W_LAYERS)
    Sweep(surface_of(vol), tmp_path / "bf", fast, device="cpu").run_map(spec, model2, 0, "reverse")
    assert sum(model2.batches) == sum(model.batches) and max(model2.batches) <= 5


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
def test_fast_resume_checks_effective_batch(tmp_path, device):
    surf = surface_of(synthetic_volume(9))
    spec = fake_spec()
    spec.options["fast_batch"] = 2
    spec.forward = lambda _module, x: torch.full_like(x[:, 0, 0], float(x.shape[0]))
    cfg = dict(depths=[0], orientations=("reverse",), mode="fast", precision="fp32")

    first = Sweep(surf, tmp_path / "original", SweepConfig(**cfg, batch=2), device=device)
    assert first.run_reader(spec, None)[0].tiles > 0
    old_map = first.map_path(spec, "reading", 0)
    old_marker = first.done_path(spec, "reading", 0)
    saved_map, saved_marker = old_map.read_bytes(), old_marker.read_bytes()

    for batch in (None, 0, 2):
        compatible = Sweep(surf, first.out, SweepConfig(**cfg, batch=batch), device=device)
        assert compatible.run_reader(spec, None) == []

    changed = SweepConfig(**cfg, batch=3)
    fresh = Sweep(surf, tmp_path / "fresh", changed, device=device)
    assert fresh.run_reader(spec, None)[0].tiles > 0
    assert not np.array_equal(iox.read_tif(fresh.map_path(spec, "reading", 0)), iox.read_tif(old_map))

    with pytest.raises(RuntimeError, match="made with batch 2, requested 3"):
        Sweep(surf, first.out, changed, device=device).run_reader(spec, None)
    assert old_map.read_bytes() == saved_map
    assert old_marker.read_bytes() == saved_marker


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_resume_checks_tile_group_limit(tmp_path, mode):
    spec = fake_spec()
    surf = surface_of(synthetic_volume())
    tile_bytes = W_LAYERS * TILE * TILE * 4

    def sweep(budget):
        cfg = SweepConfig(depths=[0], orientations=("reverse",), mode=mode, precision="fp32",
                          batch=2, group_bytes=budget)
        return Sweep(surf, tmp_path, cfg, device="cpu")

    first = sweep(1)
    assert len(first.run_reader(spec, None)) == 1
    marker = first.done_path(spec, "reading", 0)
    raw = first.raw_path(spec, "reading", 0)
    saved = marker.read_bytes(), raw.read_bytes()
    assert sweep(2 * tile_bytes + 1).run_reader(spec, None) == []  # same two-tile minimum
    with pytest.raises(RuntimeError, match="group limit 2, requested 4"):
        sweep(4 * tile_bytes).run_reader(spec, None)
    assert (marker.read_bytes(), raw.read_bytes()) == saved

    legacy = json.loads(marker.read_bytes())
    assert legacy.pop("group_tiles") == 2
    iox.write_json(marker, legacy)
    assert len(first.run_reader(spec, None)) == 1
    assert first.run_reader(spec, None) == []


@pytest.mark.parametrize("phases", [(), ((1,),), ((1, -1),), ((1, 0.5),)])
def test_run_rejects_invalid_phases_before_preparation(tmp_path, monkeypatch, phases):
    from inksweep.runner import run

    def unexpected_open(*args, **kwargs):
        pytest.fail("opened surface before validating phases")

    monkeypatch.setattr(iox, "open_surface", unexpected_open)
    out = tmp_path / "sweep"
    cfg = SweepConfig(depths=[0], phases=phases)
    with pytest.raises(ValueError, match="at least one phase|two nonnegative integers"):
        run("unused", str(out), ["fake"], cfg, devices=("cpu",))
    assert not out.exists()


@pytest.mark.parametrize("merge", ["mean", "select"])
def test_repeated_pads_only_conflict_when_saving_phases(merge):
    cfg = SweepConfig(depths=[0], phases=((0, 0), (0, 0)), phase_merge=merge)
    cfg.validate()
    cfg.keep_phases = True
    with pytest.raises(ValueError, match="distinct phase pads"):
        cfg.validate()


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_compile_padding_and_resume(tmp_path, mode):
    spec = fake_spec()
    surface = surface_of(synthetic_volume(h=32, w=32))
    seen = []

    class RecordBatch(nn.Module):
        def forward(self, x):
            seen.append(len(x))
            return x.mean(2)

    def run(folder, flag):
        cfg = SweepConfig(depths=[0], orientations=("reverse",), mode=mode, batch=4, compile=flag)
        sweep = Sweep(surface, tmp_path / folder, cfg, device="cpu")
        # Supply a prepared module to test the engine's batch shapes without invoking the compiler.
        sweep.run_reader(spec, None, module=RecordBatch().eval())

    run("fresh", True)
    assert seen == [4 if mode == "fast" else 1]
    seen.clear()
    for flag in (False, True, True, False):
        run("resume", flag)
    assert seen == ([1, 4, 1] if mode == "fast" else [1])


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_channels_last_resume(tmp_path, mode):
    spec = fake_spec()
    surface = surface_of(synthetic_volume(h=32, w=32))

    def run(channels_last):
        cfg = SweepConfig(depths=[0], orientations=("reverse",), mode=mode, channels_last=channels_last)
        sweep = Sweep(surface, tmp_path, cfg, device="cpu")
        return len(sweep.run_reader(spec, None))

    counts = [run(flag) for flag in (False, True, True, False)]
    assert counts == ([1, 1, 0, 1] if mode == "fast" else [1, 0, 0, 0])


@pytest.mark.parametrize("mode", ["exact", "fast"])
@pytest.mark.parametrize("prune", [False, True])
def test_select_resume_rebuilds_after_pruning_change(tmp_path, mode, prune):
    vol = synthetic_volume(3)
    mask = np.zeros(vol.shape[1:], bool)
    mask[30:38, 40:50] = True
    spec = fake_spec()

    class BatchMean(nn.Module):
        def forward(self, x):
            return x.mean(2) - x.mean()

    def run(folder, use_masks):
        cfg = SweepConfig(depths=[0], orientations=("reverse",), phases=((0, 0), (8, 20)),
                          phase_merge="select", mode=mode, batch=4, need_masks=use_masks)
        sweep = Sweep(surface_of(vol), tmp_path / folder, cfg, device="cpu", phase_mask=mask)
        records = sweep.run_reader(spec, None, module=BatchMean().eval())
        return records, sweep.raw_path(spec, "reading", 0).read_bytes()

    _, original = run("resume", prune)
    _, expected = run("fresh", not prune)
    if mode == "fast":
        assert original != expected  # the batch mean changes when individual tiles are dropped
    records, actual = run("resume", not prune)
    assert len(records) == 1
    assert actual == expected
    assert run("resume", not prune) == ([], expected)


def test_full_phase_request_rebuilds_pruned_tiffs(tmp_path):
    vol = synthetic_volume(3)
    mask = np.zeros(vol.shape[1:], bool)
    mask[30:38, 40:50] = True
    spec = fake_spec()
    pad = (8, 20)

    def sweep(folder, prune):
        cfg = SweepConfig(depths=[0], orientations=("reverse",), phases=((0, 0), pad),
                          phase_merge="select", need_masks=prune, keep_phases=True)
        return Sweep(surface_of(vol), tmp_path / folder, cfg, device="cpu", phase_mask=mask)

    pruned = sweep("resume", True)
    pruned.run_reader(spec, None)
    phase = pruned.raw_path(spec, "reading", 0, pad)
    original_phase = phase.read_bytes()
    merged = pruned.map_path(spec, "reading", 0).read_bytes()
    full = sweep("fresh", False)
    full.run_reader(spec, None)
    expected = full.raw_path(spec, "reading", 0, pad).read_bytes()
    assert original_phase != expected
    assert full.map_path(spec, "reading", 0).read_bytes() == merged

    resumed = sweep("resume", False)
    assert len(resumed.run_reader(spec, None)) == 1
    assert phase.read_bytes() == expected
    assert resumed.run_reader(spec, None) == []
    assert len(pruned.run_reader(spec, None)) == 1
    assert phase.read_bytes() == original_phase
    assert pruned.run_reader(spec, None) == []


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")),
])
@pytest.mark.parametrize("damage", ["orphan", "empty", "truncated", "interrupted", "first_write"])
def test_repair_only_incomplete_depth(tmp_path, monkeypatch, device, damage):
    vol = synthetic_volume(9)
    spec = fake_spec()
    phases = ((0, 0), (4, 4))

    def sweep(keep=True, checkpoint="A"):
        cfg = SweepConfig(depths=[0, 1], orientations=("reverse",), phases=phases, phase_merge="mean",
                          keep_raw=keep, keep_phases=keep)
        return Sweep(surface_of(vol), tmp_path, cfg, device=device, checkpoint_hashes={spec.name: [checkpoint]})

    original = sweep()
    original.run_reader(spec, None, depths=[0] if damage == "first_write" else [0, 1])

    def outputs(depth):
        return [original.map_path(spec, "reading", depth), original.raw_path(spec, "reading", depth),
                *(original.raw_path(spec, "reading", depth, pad) for pad in phases)]

    sibling = outputs(0) + [original.done_path(spec, "reading", 0)]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in sibling]
    paths = outputs(1)
    marker = original.done_path(spec, "reading", 1)
    if damage != "first_write":
        expected = [p.read_bytes() for p in paths]
    if damage == "orphan":
        paths[0].unlink()
        assert [r.depth for r in sweep(keep=False).run_reader(spec, None)] == [1]
        assert [p.read_bytes() for p in paths] == expected
        assert sweep(keep=False).run_reader(spec, None) == []
    elif damage == "empty":
        paths[0].write_bytes(b"")
    elif damage == "truncated":
        paths[-1].write_bytes(expected[-1][:len(expected[-1]) // 2])
    else:
        if damage == "interrupted":
            paths[1].unlink()
        write = iox.write_json

        def interrupt(path, record):
            if path == marker and not record.get("write_pending"):
                raise InterruptedError("before completion")
            return write(path, record)

        with monkeypatch.context() as fault:
            fault.setattr(iox, "write_json", interrupt)
            with pytest.raises(InterruptedError, match="before completion"):
                sweep().run_reader(spec, None)
        if damage == "first_write":
            expected = [p.read_bytes() for p in paths]
        with pytest.raises(RuntimeError, match="different checkpoints"):
            sweep(checkpoint="B").run_reader(spec, None, depths=[1])

    assert [r.depth for r in sweep().run_reader(spec, None)] == [1]
    assert [p.read_bytes() for p in paths] == expected
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in sibling] == before
    assert sweep().run_reader(spec, None) == []


@pytest.mark.parametrize("artifact", ["map", "raw", "phase"])
def test_verified_resume_repairs_same_size_damage(tmp_path, monkeypatch, artifact):
    spec = fake_spec()
    cfg = SweepConfig(depths=[0], orientations=("reverse",), phases=((0, 0), (4, 4)),
                      phase_merge="mean", keep_phases=True)
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    sweep.run_reader(spec, None)
    cfg.verify_output_hashes = True
    assert [r.depth for r in sweep.run_reader(spec, None)] == [0]  # no digests yet
    assert sweep.run_reader(spec, None) == []

    path = {"map": sweep.map_path(spec, "reading", 0),
            "raw": sweep.raw_path(spec, "reading", 0),
            "phase": sweep.raw_path(spec, "reading", 0, (4, 4))}[artifact]
    expected = path.read_bytes()
    path.write_bytes(expected[:-1] + bytes([expected[-1] ^ 1]))
    cfg.verify_output_hashes = False
    with monkeypatch.context() as fast:
        fast.setattr(iox, "sha256_file", lambda p: pytest.fail(f"unexpected hash of {p}"))
        assert sweep.run_reader(spec, None) == []

    cfg.verify_output_hashes = True
    if artifact == "phase":
        cfg.keep_phases = False
        assert sweep.run_reader(spec, None) == []
        cfg.keep_phases = True
    assert [r.depth for r in sweep.run_reader(spec, None)] == [0]
    assert path.read_bytes() == expected
    assert sweep.run_reader(spec, None) == []


@pytest.mark.parametrize("hashes", [None, [], {}, 42, "ab", "g" * 64, "F" * 64])
def test_default_resume_rejects_invalid_digest(tmp_path, monkeypatch, hashes):
    spec = fake_spec()
    cfg = SweepConfig(depths=[0], orientations=("reverse",), keep_raw=False)
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    sweep.run_reader(spec, None)
    marker = sweep.done_path(spec, "reading", 0)
    rec = json.loads(marker.read_bytes())
    monkeypatch.setattr(iox, "sha256_file", lambda p: pytest.fail(f"unexpected hash of {p}"))
    assert sweep.is_done(spec, "reverse", 0)  # no hashes recorded
    if isinstance(hashes, (int, str)):
        hashes = {rec["files"]["map"]: hashes}
    rec["output_sha256"] = hashes
    iox.write_json(marker, rec)
    assert not sweep.is_done(spec, "reverse", 0)


@pytest.mark.parametrize("artifact", ["map", "raw", "phase"])
def test_default_resume_repairs_only_requested_digest(tmp_path, monkeypatch, artifact):
    spec = fake_spec()
    cfg = SweepConfig(depths=[0, 1], orientations=("reverse",), phases=((0, 0), (4, 4)),
                      phase_merge="mean", keep_phases=True, verify_output_hashes=True)
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    sweep.run_reader(spec, None)
    marker = sweep.done_path(spec, "reading", 1)
    rec = json.loads(marker.read_bytes())
    key = rec["phase_outputs"][-1] if artifact == "phase" else rec["files"][artifact]
    del rec["output_sha256"][key]
    iox.write_json(marker, rec)

    cfg.verify_output_hashes = False
    monkeypatch.setattr(iox, "sha256_file", lambda p: pytest.fail(f"unexpected hash of {p}"))
    cfg.keep_raw = cfg.keep_phases = False
    assert sweep.is_done(spec, "reverse", 1) == (artifact != "map")
    cfg.keep_raw = cfg.keep_phases = True
    assert [r.depth for r in sweep.run_reader(spec, None)] == [1]
    assert sweep.run_reader(spec, None) == []


@pytest.mark.parametrize("seconds, display", [(87.04, "0.29"), (12500.0, "0.002"), (0.0, "-")])
def test_reader_logs_tile_rate(tmp_path, monkeypatch, caplog, seconds, display):
    cfg = SweepConfig(depths=[0], orientations=("reverse",))
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    rec = MapRecord("fake", "reverse", "reading", 0, seconds=seconds, tiles=25, shape_model=(70, 101))
    monkeypatch.setattr(sweep, "run_map", lambda *args: rec)
    with caplog.at_level("INFO", logger="inksweep"):
        sweep.run_reader(fake_spec(), None)
    assert f"({display} tiles/s)" in caplog.text
