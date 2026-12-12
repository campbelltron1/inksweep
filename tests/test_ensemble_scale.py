"""Preview scale bars refer to the displayed crop, in the original voxel units."""
import cv2
import numpy as np
import pytest

from inksweep import ensemble


@pytest.mark.parametrize("width, voxel_um, label, span", [
    (768, 2.4, "1 mm", 417),
    (128, 2.4, None, None),
    (1178, 8.64, "1 cm", 1157),  # Last pixel is just inside the crop.
    (1177, 8.64, "1 mm", 116),
    (768, None, None, None),
    (60, 50.0, None, None),  # The shorter bar fits, but its label would be cut off.
    (768, 1e-12, None, None),
    (768, 1e-310, None, None),
])
def test_preview_scale_uses_available_width(monkeypatch, width, voxel_um, label, span):
    plane = np.zeros((10, 5000), np.float32)
    cfg = ensemble.EnsembleConfig([], [], [], area=(5, 0, 5 + width, 10), voxel_um=voxel_um)
    labels = []
    put_text = cv2.putText

    def record(image, text, *args):
        labels.append(text)
        return put_text(image, text, *args)

    monkeypatch.setattr(cv2, "putText", record)
    preview = ensemble.overlay(plane, 0, 1, plane, 0, 1, plane == 0, (True, True), cfg, 0, 2)
    assert labels[-1].startswith("ink:")
    assert labels[:-1] == ([] if label is None else [label])
    if span is not None:
        # OpenCV includes both endpoints. The distance between them gives the scale.
        row = preview[10 + 25]
        assert (row[20:21 + span] == 255).all()
        assert (row[19] == 24).all()
        if 21 + span < width:
            assert (row[21 + span] == 24).all()
