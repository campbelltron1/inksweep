import numpy as np
import pytest

from inksweep import ensemble, io


@pytest.mark.parametrize(
    "write_depths,display_depth,invalid",
    [([-3], 0, -3), ([0], -3, -3), ([2], 0, 2), ([0], 2, 2)],
)
def test_invalid_ct_depth_fails_before_reading_or_writing(
    tmp_path, monkeypatch, write_depths, display_depth, invalid,
):
    def unexpected_read(*args):
        pytest.fail("read a CT block before validating the request")

    surface = io.SurfaceVolume(
        path=None, name="fixture", layers=np.ones((4, 6, 8), np.uint8), kind="mem",
    )
    monkeypatch.setattr(surface, "iter_row_blocks", unexpected_read)
    config = ensemble.EnsembleConfig([], [0], write_depths, display_depth=display_depth)

    with pytest.raises(ValueError, match=rf"fixture: CT depth {invalid} outside \[-2, 1\]"):
        ensemble.compute(tmp_path, surface, config)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("n_layers", [1, 4, 5])
def test_ct_depth_endpoints_select_first_and_last_planes(n_layers):
    volume = np.broadcast_to(np.arange(1, n_layers + 1, dtype=np.uint8)[:, None, None], (n_layers, 129, 8))
    surface = io.SurfaceVolume(path=None, name="fixture", layers=volume, kind="mem")
    mid = n_layers // 2
    first, last = -mid, n_layers - mid - 1

    _, _, context = ensemble._ct_stats(surface, sorted({first, last}))

    np.testing.assert_array_equal(context["ct"][first], volume[0])
    np.testing.assert_array_equal(context["ct"][last], volume[-1])
