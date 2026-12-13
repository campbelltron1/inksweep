"""Villa readers can receive views or reused logits from a model."""
import pytest
import torch

from inksweep.readers.villa import villa_reader


@pytest.mark.parametrize("mirror", [False, True])
def test_villa_preserves_input_view(mirror):
    reader = villa_reader("view", [], tile=8, depth=3, tta_mirror=mirror)
    batch = torch.linspace(-2, 2, 2 * 3 * 8 * 8).reshape(2, 1, 3, 8, 8)
    original = batch.clone()

    def center(x):
        return x[:, :, 1]

    probability = reader.postprocess(reader.forward(center, batch))
    torch.testing.assert_close(probability, center(original).sigmoid())
    assert torch.equal(batch, original)


def test_villa_accepts_broadcast_logits():
    reader = villa_reader("broadcast", [], tile=8)
    values = torch.tensor([-1.0, 1.0]).view(2, 1, 1, 1)
    probability = reader.postprocess(values.expand(2, 1, 4, 4))
    torch.testing.assert_close(probability, values.sigmoid().expand(2, 1, 8, 8))
