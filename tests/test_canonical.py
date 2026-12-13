"""CPU clipping and scaling for the canonical reader."""
import numpy as np
import pytest
import torch

from inksweep.readers.canonical import canonical_reader


@pytest.mark.parametrize("batch", [None, 1, 3])
def test_cpu_preprocess_gathered_bytes(monkeypatch, batch):
    # phase_map gathers [depth, batch, height, width] before moving the batch axis.
    stack = torch.arange(256, dtype=torch.uint8).repeat(4, batch or 1, 1).reshape(4, -1, 16, 16)
    stack = stack[:, 0] if batch is None else stack.transpose(0, 1)
    before = stack.clone()
    values = before.numpy().reshape(-1, 4, 16, 16)
    expected = np.minimum(values, 200).astype(np.float32) / np.float32(200)
    indices = stack[None] if batch is None else stack
    reference = torch.arange(256, dtype=torch.float32)[indices.long()][:, None]

    def no_long_indices(*args, **kwargs):
        pytest.fail("allocated an int64 index per input voxel")

    monkeypatch.setattr(torch.Tensor, "long", no_long_indices)
    got = canonical_reader().preprocess(stack)
    assert got.dtype == torch.float32
    assert np.array_equal(got.numpy(), expected[:, None])
    assert got.stride() == reference.stride()
    assert torch.equal(stack, before)


def test_cpu_preprocess_singleton_channels_last():
    stack = torch.arange(256, dtype=torch.uint8).reshape(1, 4, 8, 8).contiguous(memory_format=torch.channels_last)
    table = torch.from_numpy(np.minimum(np.arange(256), 200).astype(np.float32) / np.float32(200))
    expected = table[stack.long()][:, None]
    got = canonical_reader().preprocess(stack)
    assert torch.equal(got, expected)
    assert got.stride() == expected.stride()
