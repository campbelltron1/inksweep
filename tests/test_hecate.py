"""Checks for Hecate's image and per-column support channels."""
import numpy as np
import pytest
import torch

from inksweep.readers.hecate import hecate_reader


@pytest.mark.parametrize("spacing,divisor", [(9.6, 255), (2.4, 200)])
@pytest.mark.parametrize("single", [False, True])
def test_cpu_preprocess_strided_bytes(monkeypatch, spacing, divisor, single):
    reader = hecate_reader(spacing)
    stack = torch.arange(256, dtype=torch.uint8).repeat(3, 2, 4).reshape(3, 2, 32, 32).transpose(0, 1)
    stack[:, :, :2] = 0
    stack[:, 0, 2] = 0
    if single:
        stack = stack[0]
    before = stack.clone()
    values = before.numpy().reshape(-1, 3, 32, 32)
    image = values.astype(np.float32) / np.float32(divisor)
    support = np.broadcast_to(values.any(axis=1, keepdims=True), values.shape)
    expected = np.stack([image, support], axis=1)

    def no_long_indices(*args, **kwargs):
        pytest.fail("allocated an int64 index per input voxel")

    monkeypatch.setattr(torch.Tensor, "long", no_long_indices)
    got = reader.preprocess(stack)
    assert got.dtype == torch.float32 and got.is_contiguous()
    assert np.array_equal(got.numpy(), expected)
    assert torch.equal(stack, before)
