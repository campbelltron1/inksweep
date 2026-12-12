from unittest.mock import Mock

import numpy as np
import pytest

from inksweep import runner
from inksweep.sweep import SweepConfig


@pytest.fixture
def checkpoints(tmp_path, monkeypatch):
    surface = runner.iox.SurfaceVolume(tmp_path, "fixture", np.ones((4, 64, 80), np.uint8), "array")
    resolve = Mock(side_effect=RuntimeError("checkpoint resolution"))
    monkeypatch.setattr(runner.iox, "open_surface", Mock(return_value=surface))
    monkeypatch.setattr(runner, "resolve_checkpoints", resolve)
    return resolve


def run(out, **options):
    ensemble = dict(models=["hecate"], stat_depths=[0], write_depths=[0], display_depth=0)
    runner.run("fixture", str(out), ["hecate"], SweepConfig(depths=[0]), devices=("cpu",),
               ensemble_cfg=ensemble | options)


@pytest.mark.parametrize("options, message", [
    (dict(models=["hecate", "hecate"]), "duplicate ensemble model"),
    (dict(orientation="sideways"), "orientation"),
    (dict(orientation=None), "orientation"),
    (dict(area=(80, 0, 90, 30)), "preview area"),
    (dict(area=(0, -8, 10, -10)), "preview area"),
    (dict(area=(0, 0, 10)), "preview area"),
    (dict(area=(0, 0, 1.5, 10)), "preview area"),
    (dict(display_depth=-3), "CT depth -3"),
    (dict(display_depth=2), "CT depth 2"),
    (dict(write_depths=[0, -3]), "CT depth -3"),
    (dict(write_depths=[2]), "CT depth 2"),
])
def test_invalid_ensemble_stops_before_checkpoints_and_output(tmp_path, checkpoints, options, message):
    out = tmp_path / "run"
    with pytest.raises(ValueError, match=message):
        run(out, **options)
    if "orientation" in options or "models" in options:
        runner.iox.open_surface.assert_not_called()
    checkpoints.assert_not_called()
    assert not out.exists()


@pytest.mark.parametrize("options", [
    dict(models=[], orientation="sideways", write_depths=[2]),
    dict(area=(-7, -5, 90, 70), write_depths=[-2, 1], display_depth="-2", stat_depths=[-9, 9]),
    dict(orientation="both"),
    dict(orientation="none"),
])
def test_disabled_or_valid_ensemble_reaches_checkpoints(tmp_path, checkpoints, options):
    with pytest.raises(RuntimeError, match="checkpoint resolution"):
        run(tmp_path / "run", **options)
    checkpoints.assert_called_once()
