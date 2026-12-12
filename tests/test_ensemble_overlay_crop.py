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
