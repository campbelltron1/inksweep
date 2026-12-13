"""The sweep engine on synthetic data with a tiny deterministic reader, against a transcription of villa's tiling.

The reference functions below re-implement, independently of the engine, what villa ``infer`` does for one map:
schedule the sliding grid, skip all-zero raw patches, add ``probability * weight`` patch by patch in grid order into
float32 sums, divide where the weight exceeds 1e-6, clip. Tile phases are reproduced by physically padding the volume
(``pad_render.py``) and cropping (``merge_tile_phase.py``).
"""
import numpy as np
import pytest
import torch
from torch import nn

from inksweep import io as iox
from inksweep.readers.spec import ReaderSpec
from inksweep.sweep import Sweep, SweepConfig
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


def test_orientation_changes_the_map(tmp_path):
    vol = synthetic_volume(1)
    cfg = SweepConfig(depths=[0], orientations=("forward", "reverse"), mode="exact")
    f, _, _ = run_one(tmp_path, vol, fake_spec(), cfg, 0, "forward", sub="f")
    r, _, _ = run_one(tmp_path, vol, fake_spec(), cfg, 0, "reverse", sub="r")
    assert not np.array_equal(f, r)
    assert np.array_equal(r, villa_reference_map(vol, 0, "reverse"))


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


@pytest.mark.parametrize("mode", ["exact", "fast"])
@pytest.mark.parametrize("selected", [0, 1])
def test_unselected_phase_skips_scheduling(tmp_path, monkeypatch, mode, selected):
    vol = synthetic_volume()
    spec = fake_spec()
    cfg = SweepConfig(depths=[0], phases=((0, 0), (8, 20)), phase_merge="select", mode=mode, keep_phases=True)
    mask = np.full(vol.shape[1:], bool(selected))
    sweep = Sweep(surface_of(vol), tmp_path, cfg, device="cpu", phase_mask=mask)
    scheduled = []
    batches = sweep.tile_batches

    def record(spec, canvas, need, pad, batch_size):
        scheduled.append(pad)
        return batches(spec, canvas, need, pad, batch_size)

    monkeypatch.setattr(sweep, "tile_batches", record)
    rec = sweep.run_map(spec, spec.load(None, sweep.device), 0, "reverse")
    assert scheduled == [cfg.phases[selected]]
    assert rec.phases[selected]["tiles"] == rec.tiles > 0
    assert rec.phases[1 - selected]["tiles"] == 0
    for i, pad in enumerate(cfg.phases):
        phase = iox.read_tif(sweep.raw_path(spec, cfg.side("reverse"), 0, pad))
        assert phase.shape == mask.shape and phase.dtype == np.float32
        if i == selected:
            np.testing.assert_array_equal(phase, iox.read_tif(tmp_path / rec.files["raw"]))
        else:
            assert not phase.any()
    assert sweep.is_done(spec, "reverse", 0)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_empty_window_returns_compact_phase(tmp_path, mode):
    vol = np.zeros((11, 17, 19), dtype=np.uint8)
    vol[0] = 255  # occupied surface, but no tile has data at depth zero
    cfg = SweepConfig(depths=[0], mode=mode)
    sweep = Sweep(surface_of(vol), tmp_path, cfg, device="cpu")
    spec = fake_spec()
    phase, tiles = sweep.phase_map(spec, None, 0, "reverse", (3, 8), 1, pytest.fail, 3)
    assert tiles == 0 and tuple(phase.shape) == vol.shape[1:]
    assert phase.dtype == torch.float32 and not phase.any()
    assert phase.untyped_storage().nbytes() == phase.numel() * phase.element_size()


def test_empty_window_checks_blend_weight(tmp_path):
    vol = np.zeros((11, 17, 19), dtype=np.uint8)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    spec = fake_spec(stitch="clamp", min_weight=1e100)
    with pytest.raises(RuntimeError, match="overflow"):
        sweep.phase_map(spec, None, 0, "reverse", (0, 0), 0, pytest.fail, 3)


def test_empty_window_checks_crop_without_mask(tmp_path):
    vol = np.zeros((11, 16, 19), dtype=np.uint8)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    spec = fake_spec().with_options(voxel_size_um=13.5)
    with pytest.raises(ValueError, match="offset"):
        sweep.phase_map(spec, None, 0, "reverse", (1, 0), 1, pytest.fail, 3)


@pytest.mark.parametrize("pad", [(0, 0), (3, 11)])
def test_need_mask_preserves_source_and_padding(tmp_path, pad):
    vol = synthetic_volume()
    mask = vol[0] > 127
    mask.flags.writeable = False
    cfg = SweepConfig(depths=[0], phases=((0, 0), (3, 11)), phase_merge="select")
    sweep = Sweep(surface_of(vol), tmp_path, cfg, device="cpu", phase_mask=mask)
    spec = fake_spec()
    shape = sweep.model_shape(spec, pad)
    for phase, expected in enumerate((~mask, mask)):
        need = sweep.need_mask(spec, phase, pad, shape)
        assert need.dtype == bool and not np.shares_memory(need, sweep.phase_mask)
        np.testing.assert_array_equal(need, np.pad(expected, ((pad[0], 0), (pad[1], 0))))
    with pytest.raises(ValueError, match="offset"):
        sweep.need_mask(spec, 0, (1, 2), shape)
    cfg.need_masks = False
    assert sweep.need_mask(spec, 0, pad, shape) is None
    cfg.need_masks, cfg.phase_merge = True, "mean"
    assert sweep.need_mask(spec, 0, pad, shape) is None


@pytest.mark.parametrize("true_byte", [1, 2, 255])
def test_box_counts_cpu_boolean_storage(tmp_path, monkeypatch, true_byte):
    import cv2

    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, SweepConfig(depths=[0]), device="cpu")
    raw = np.array([[0, true_byte, 0], [true_byte, 0, true_byte]], dtype=np.uint8)
    original = raw.copy()
    mask = torch.from_numpy(raw.view(bool))
    integral = cv2.integral
    shared = []

    def record(src, **kwargs):
        shared.append(np.shares_memory(src, raw))
        return integral(src, **kwargs)

    monkeypatch.setattr(cv2, "integral", record)
    origins = np.array([[0, 0], [-1, 0], [0, 1], [1, 2], [2, 3]])
    counts = sweep._box_counts(mask, origins, 2)
    assert counts.dtype == np.int64
    np.testing.assert_array_equal(counts, [2, 1, 2, 1, 0])
    np.testing.assert_array_equal(raw, original)
    if true_byte == 1:
        assert shared == [True]


@pytest.mark.parametrize("dtype", [np.int8, np.int64])
def test_box_counts_clips_tiles_and_preserves_mask(tmp_path, dtype):
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, SweepConfig(depths=[0]), device="cpu")
    mask = torch.zeros((140, 130), dtype=torch.bool).T
    mask[0, 0] = mask[-1, -1] = True
    original = mask.clone()
    origins = np.array([[120, 120], [-1, -1], [-40, -40], [40, 40], [0, 0]], dtype=dtype)
    counts = sweep._box_counts(mask, origins, 32)
    assert counts.dtype == np.int64
    np.testing.assert_array_equal(counts, [1, 1, 0, 0, 1])
    np.testing.assert_array_equal(sweep._box_counts(mask, origins[::-1], 32), counts[::-1])
    assert torch.equal(mask, original)


@pytest.mark.parametrize("pad", [(0, 0), (45, 0), (0, 39), (45, 39)])
def test_native_occupancy_reuses_unpadded_mask(tmp_path, monkeypatch, pad):
    vol = np.zeros((11, 49, 57), dtype=np.uint8)
    vol[0, 0, 0] = vol[-1, -1, -1] = 255  # occupied only outside the current window
    spec = fake_spec()
    spec.skip_empty = "none"
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    canvas = sweep.canvas(spec, 0, "forward", pad)
    count = sweep._box_counts

    def check_mask(mask, origins, tile):
        assert mask is sweep.occupancy
        return count(mask, origins, tile)

    monkeypatch.setattr(sweep, "_box_counts", check_mask)
    batches = sweep.tile_batches(spec, canvas, None, pad, batch_size=3)
    occupied = np.pad(vol.any(0), ((pad[0], 0), (pad[1], 0)))
    expected = [[y, x] for y in sliding_positions(occupied.shape[0], TILE, STRIDE)
                for x in sliding_positions(occupied.shape[1], TILE, STRIDE)
                if occupied[y:y + TILE, x:x + TILE].any()]
    assert [b.tolist() for b in batches] == [expected[i:i + 3] for i in range(0, len(expected), 3)]


@pytest.mark.parametrize("mode", ["exact", "fast"])
@pytest.mark.parametrize("schedule,skip", [("grid", "none"), ("grid", "tile"), ("occupancy", "tile"),
                                           ("occupancy", "batch")])
def test_unfiltered_batches_slice_the_grid(tmp_path, monkeypatch, mode, schedule, skip):
    spec = fake_spec()
    spec.schedule = schedule
    spec.skip_empty = skip
    vol = np.zeros((W_LAYERS, TILE, TILE * 3), dtype=np.uint8)
    if skip != "none":
        vol[-1, 0, ::STRIDE] = 255
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0], mode=mode), device="cpu")
    canvas = sweep.canvas(spec, 0, "forward", (0, 0))
    grid = np.array([[0, x] for x in range(0, TILE * 2 + 1, STRIDE)], dtype=np.int64)
    monkeypatch.setattr("inksweep.sweep.sliding_grid", lambda *args: grid)

    batches = sweep.tile_batches(spec, canvas, None, (0, 0), batch_size=3)
    assert [len(b) for b in batches] == [3, 2]
    np.testing.assert_array_equal(np.concatenate(batches), grid)
    assert all(np.shares_memory(b, grid) for b in batches)


def test_fast_phase_releases_batch_arrays_before_forward(tmp_path, monkeypatch):
    import weakref

    cfg = SweepConfig(depths=[0], mode="fast", group_bytes=1)
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, cfg, device="cpu")
    refs = []
    sizes = []

    def schedule(*args):
        grid = np.array([[0, 0], [0, 3], [2, 0], [1, 1], [3, 2]], dtype=np.int64)
        batches = [grid[2:4], grid[:1], grid[4:]]
        refs.extend(weakref.ref(b) for b in [grid, *batches])
        return batches

    def forward(x):
        assert all(ref() is None for ref in refs)
        sizes.append(len(x))
        return x[:, :, 0]

    monkeypatch.setattr(sweep, "tile_batches", schedule)
    _, count = sweep.phase_map(fake_spec(), None, 0, "reverse", (0, 0), 0, forward, 2)
    assert count == 4 and sizes == [2, 1, 1]


def test_phase_releases_selection_mask_before_forward(tmp_path, monkeypatch):
    import weakref

    vol = synthetic_volume()
    cfg = SweepConfig(depths=[0], phases=((0, 0), (8, 20)), phase_merge="select")
    sweep = Sweep(surface_of(vol), tmp_path, cfg, device="cpu", phase_mask=vol[0] > 0)
    masks = []
    make_mask = sweep.need_mask

    def record(*args):
        mask = make_mask(*args)
        masks.append(weakref.ref(mask))
        return mask

    def forward(x):
        assert masks[-1]() is None
        return x[:, :, 0]

    monkeypatch.setattr(sweep, "need_mask", record)
    _, count = sweep.phase_map(fake_spec(), None, 0, "reverse", cfg.phases[1], 1, forward, 3)
    assert count > 0


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_selected_tiles_reuse_grid_without_integral(tmp_path, monkeypatch, mode):
    spec = fake_spec()
    spec.stride = TILE
    vol = np.ones((W_LAYERS, TILE, TILE * 3), dtype=np.uint8)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0], mode=mode), device="cpu")
    grid = np.array([[0, 0], [0, TILE], [0, TILE * 2]])
    monkeypatch.setattr("inksweep.sweep.sliding_grid", lambda *args: grid)
    need = np.zeros(vol.shape[1:], bool)
    need[-1, TILE - 1::TILE] = True

    def reject_integral(mask):
        pytest.fail("each tile already has a selected pixel at the far corner")

    monkeypatch.setattr("inksweep.tiling._mask_integral", reject_integral)
    batches = sweep.tile_batches(spec, sweep.vol, need, (0, 0), batch_size=2)
    assert [len(b) for b in batches] == [2, 1]
    np.testing.assert_array_equal(np.concatenate(batches), grid)
    assert all(np.shares_memory(b, grid) for b in batches)


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_selection_keeps_reference_batches_only_in_exact_mode(tmp_path, mode):
    spec = fake_spec()
    spec.stride = TILE
    vol = np.ones((W_LAYERS, TILE, TILE * 5), dtype=np.uint8)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0], mode=mode), device="cpu")
    need = np.zeros(vol.shape[1:], bool)
    need[0, [TILE, TILE * 4]] = True
    batches = sweep.tile_batches(spec, sweep.vol, need, (0, 0), batch_size=2)
    expected = [[0, TILE], [TILE * 4]] if mode == "exact" else [[TILE, TILE * 4]]
    assert [b[:, 1].tolist() for b in batches] == expected


@pytest.mark.parametrize("skip,expected", [
    ("tile", [[2], [4]]),
    ("batch", [[0, 1], [2, 3], [4]]),
])
def test_exact_selection_with_partly_empty_batches(tmp_path, skip, expected):
    spec = fake_spec()
    spec.stride = TILE
    spec.schedule = "grid"
    spec.skip_empty = skip
    vol = np.zeros((W_LAYERS, TILE, TILE * 5), dtype=np.uint8)
    vol[0, 0, ::2 * TILE] = 255
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    need = np.zeros(vol.shape[1:], bool)
    # Only the empty tile in the first batch is needed. The final batch is short.
    need[0, [TILE, 2 * TILE, 4 * TILE]] = True
    batches = sweep.tile_batches(spec, sweep.vol, need, (0, 0), batch_size=2)
    assert [(b[:, 1] // TILE).tolist() for b in batches] == expected


@pytest.mark.parametrize("centred", [True, False])
def test_tile_centres_prove_occupancy_but_cannot_rule_it_out(tmp_path, monkeypatch, centred):
    spec = fake_spec()
    spec.stride = TILE
    vol = np.zeros((W_LAYERS, TILE, TILE * 3), dtype=np.uint8)
    offset = TILE // 2 if centred else 0
    vol[-1, offset, offset::TILE] = 255
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")

    def reject_counts(*args):
        pytest.fail("every tile already has a nonzero centre")

    if centred:
        monkeypatch.setattr(sweep, "_box_counts", reject_counts)
    batches = sweep.tile_batches(spec, sweep.vol, None, (0, 0), batch_size=2)
    assert [b.tolist() for b in batches] == [[[0, 0], [0, TILE]], [[0, TILE * 2]]]


def test_padded_tiles_can_prove_occupancy_at_the_far_corner(tmp_path, monkeypatch):
    spec = fake_spec()
    pad = (TILE - 1, TILE - 1)
    vol = np.ones((W_LAYERS, TILE, TILE), dtype=np.uint8)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    canvas = sweep.canvas(spec, 0, "forward", pad)

    def reject_counts(*args):
        pytest.fail("every tile reaches a nonzero pixel beyond the padding")

    monkeypatch.setattr(sweep, "_box_counts", reject_counts)
    batches = sweep.tile_batches(spec, canvas, None, pad, batch_size=4)
    starts = [0, STRIDE, TILE - 1]
    assert np.concatenate(batches).tolist() == [[y, x] for y in starts for x in starts]


def test_clipped_corner_cannot_borrow_a_pixel_outside_the_tile(tmp_path):
    vol = np.ones((W_LAYERS, TILE, TILE), dtype=np.uint8)
    sweep = Sweep(surface_of(vol), tmp_path, SweepConfig(depths=[0]), device="cpu")
    origins = np.array([[-TILE, 0], [0, -TILE], [TILE, 0], [0, TILE], [1 - TILE, 1 - TILE], [TILE - 1, TILE - 1]])
    assert sweep._occupied_tiles(sweep.occupancy, origins, TILE).tolist() == [False] * 4 + [True, True]


def test_resampled_occupancy_scans_window_once(tmp_path, monkeypatch):
    spec = fake_spec()
    spec.voxel_size_um = 18.0
    sweep = Sweep(surface_of(synthetic_volume()), tmp_path, SweepConfig(depths=[0]), device="cpu")
    canvas = torch.zeros((W_LAYERS, TILE, TILE * 3), dtype=torch.uint8)
    canvas[0, 0, 0] = 128
    canvas[-1, -1, -1] = 255
    scans = []
    count = sweep._box_counts

    def record(mask, origins, tile):
        scans.append(mask)
        return count(mask, origins, tile)

    monkeypatch.setattr(sweep, "_box_counts", record)
    batches = sweep.tile_batches(spec, canvas, None, (0, 0), batch_size=2)
    assert [b.tolist() for b in batches] == [[[0, 0], [0, TILE * 2]]]
    assert len(scans) == 1
    assert scans[0].dtype == torch.bool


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
