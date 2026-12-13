"""Check the v8-in CPU path with the strides used by phase_map."""
import pytest
import torch

from inksweep.readers.v8in import v8in_reader


@pytest.mark.parametrize("batch", [1, 16, 32, 33])
def test_preprocess_gathered_bytes(monkeypatch, batch):
    stack = torch.arange(256, dtype=torch.uint8).repeat(24, batch, 16).reshape(24, batch, 64, 64).transpose(0, 1)
    before = stack.clone()
    reference = torch.clamp(stack, 0, 200).float().mul_(1.0 / 255.0)

    if batch >= 32:
        def no_byte_copy(*args, **kwargs):
            pytest.fail("clipped the full byte group before casting")

        monkeypatch.setattr(torch, "clamp", no_byte_copy)

    got = v8in_reader().preprocess(stack)
    assert got.dtype == torch.float32
    assert got.stride() == reference.stride()
    assert torch.equal(got, reference)
    assert torch.equal(stack, before)
