import numpy as np
import pytest

from inksweep import ensemble


@pytest.mark.parametrize("flip", [(False, False), (True, True), (True, False), (False, True)])
@pytest.mark.parametrize("style", ["default", "dimmed-ct"])
def test_overlay_crop_matches_presliced_inputs(flip, style):
    rng = np.random.default_rng(18)
    ct = rng.random((80, 100), dtype=np.float32)
    ink = rng.standard_normal(ct.shape, dtype=np.float32)
    valid = ct > 0.1
    area = (7, 3, 65, 38)
    selection = np.s_[3:38, 7:65]
    for plane in (ct, ink, valid):
        plane.flags.writeable = False

    def render(ct, ink, valid, area):
        cfg = ensemble.EnsembleConfig([], [], [], area=area, voxel_um=8.64, style=style)
        return ensemble.overlay(ct, 0.1, 0.9, ink, -1.0, 1.0, valid, flip, cfg, 0, 2)

    np.testing.assert_array_equal(
        render(ct, ink, valid, area),
        render(ct[selection], ink[selection], valid[selection], None),
    )


@pytest.mark.parametrize("flip", [(False, False), (True, True), (True, False), (False, True)])
def test_display_rows_match_full_plane(flip):
    rng = np.random.default_rng(42)
    ct = rng.random((259, 98), dtype=np.float32)[:, ::2]
    ink = rng.standard_normal(ct.shape, dtype=np.float32)[::-1]
    valid = ct > 0.15
    for plane in (ct, ink, valid):
        plane.flags.writeable = False

    ct8 = (np.clip((ct - 0.1) / 0.8, 0, 1) * 255).astype(np.uint8)
    ct8[~valid] = 0
    grey = ensemble.to8(ct, 0.1, 0.9, valid, flip)
    assert grey.flags.c_contiguous
    np.testing.assert_array_equal(grey, ensemble.orient(ct8, flip))
    flat = np.where(valid & (ct > 0.5), 255, 0)
    np.testing.assert_array_equal(ensemble.to8(ct, 0.5, 0.5, valid, flip), ensemble.orient(flat, flip))

    # The recipe truncates the stretched planes, then rounds the blended BGR image.
    ink8 = (np.clip((ink + 1.0) / 2.0, 0, 1) * 255).astype(np.uint8)
    base = np.repeat(ct8[..., None], 3, -1).astype(np.float32) * 0.45
    alpha = 0.9 * np.clip((ink8.astype(np.float32) / 255.0 - 0.35) / 0.4, 0, 1)
    image = base * (1 - alpha[..., None]) + np.array([120, 235, 255], np.float32) * alpha[..., None]
    image[~valid] = 0
    cfg = ensemble.EnsembleConfig([], [], [], style="dimmed-ct")
    canvas = ensemble.overlay(ct, 0.1, 0.9, ink, -1.0, 1.0, valid, flip, cfg, 0, 2)
    assert canvas.shape == (len(ct) + 70, ct.shape[1], 3)
    np.testing.assert_array_equal(canvas[:-70], ensemble.orient(np.rint(image).astype(np.uint8), flip))
