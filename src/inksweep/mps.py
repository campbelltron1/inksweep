"""Apple GPU (MPS) helpers.

PyTorch's MPS backend runs ``nn.Conv3d`` as an explicit matrix product (``aten::mm``), which made Hecate's 3-D ResNet
only about 2x faster than the CPU on an M4 Pro. :func:`conv3d_as_conv2d` replaces every plain ``nn.Conv3d`` in a model
with :class:`Conv3dAs2d`, the same convolution written as a sum over the depth taps of 2-D convolutions, which MPS runs
natively: Hecate 9.6 µm then runs about 5x faster on MPS (batch 4), equal to the CPU float32 result within float32
rounding. Only applied on MPS; ``INKSWEEP_MPS_NATIVE_CONV3D=1`` keeps PyTorch's own conv3d.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn


class Conv3dAs2d(nn.Module):
    """``nn.Conv3d`` (groups 1, zero padding) as ``sum_k conv2d(x[:, :, k::stride_d], w[:, :, k])`` over depth taps."""

    def __init__(self, conv: nn.Conv3d) -> None:
        super().__init__()
        self.kd, self.sd, self.pd, self.dd = conv.kernel_size[0], conv.stride[0], conv.padding[0], conv.dilation[0]
        self.stride2, self.padding2, self.dilation2 = conv.stride[1:], conv.padding[1:], conv.dilation[1:]
        self.weight = conv.weight
        self.bias = conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:  # unbatched [C, D, H, W], as nn.Conv3d accepts
            return self.forward(x[None])[0]
        if self.bias is not None and self.bias.shape != (self.weight.shape[0],):
            raise RuntimeError(
                f"Expected a one-dimensional bias with {self.weight.shape[0]} elements, "
                f"got shape {tuple(self.bias.shape)}"
            )
        b, c = x.shape[:2]
        if self.pd:
            if x.device.type == "mps":
                # Constant padding can zero entire 256 x 256 planes on MPS.
                zeros = x.new_zeros((b, c, self.pd, *x.shape[3:]))
                x = torch.cat((zeros, x, zeros), dim=2)
            else:
                x = F.pad(x, (0, 0, 0, 0, self.pd, self.pd))
        d_out = (x.shape[2] - self.dd * (self.kd - 1) - 1) // self.sd + 1
        # Let Conv2d add the bias before rounding when there is only one depth tap.
        tap_bias = self.bias if self.kd == 1 else None
        out = None
        for k in range(self.kd):
            start = k * self.dd
            xs = x[:, :, start:start + self.sd * (d_out - 1) + 1:self.sd]          # [B, C, Do, H, W]
            xs = xs.transpose(1, 2).reshape(b * d_out, c, x.shape[3], x.shape[4])
            y = F.conv2d(xs, self.weight[:, :, k], tap_bias, self.stride2, self.padding2, self.dilation2)
            out = y if out is None else out + y
        if self.kd > 1 and self.bias is not None:
            if self.bias.dtype != out.dtype:
                # Autocast handles eligible convolution operands, including the bias.
                device_type = out.device.type
                if not (
                    torch.is_autocast_enabled(device_type)
                    and out.dtype == torch.get_autocast_dtype(device_type)
                    and self.bias.dtype in (torch.float16, torch.bfloat16, torch.float32)
                ):
                    raise RuntimeError(
                        f"Convolution output type ({out.dtype}) and bias type ({self.bias.dtype}) must match"
                    )
            out = out + self.bias.to(dtype=out.dtype)[None, :, None, None]
        return out.reshape(b, d_out, out.shape[1], out.shape[2], out.shape[3]).transpose(1, 2)


def conv3d_as_conv2d(model: nn.Module) -> int:
    """Swap eligible Conv3d children in place, returning the number of distinct modules replaced.

    Preserve modules with extra state, local hooks or a custom forward method.
    """
    replacements: dict[nn.Module, Conv3dAs2d] = {}
    visited: set[int] = set()

    def convert(parent: nn.Module) -> None:
        if id(parent) in visited:
            return
        visited.add(id(parent))
        # named_children() omits aliases, but every registered name needs the same replacement.
        for name, child in list(parent._modules.items()):
            if child is None:
                continue
            if (type(child) is nn.Conv3d and child.groups == 1 and child.padding_mode == "zeros"
                    and isinstance(child.padding, tuple)
                    and "forward" not in vars(child)
                    and not child._modules and child._parameters.keys() <= {"weight", "bias"}
                    and not child._buffers
                    and not (child._forward_pre_hooks or child._forward_hooks
                             or child._backward_pre_hooks or child._backward_hooks
                             or child._state_dict_pre_hooks or child._state_dict_hooks
                             or child._load_state_dict_pre_hooks or child._load_state_dict_post_hooks)):
                if child not in replacements:
                    replacements[child] = Conv3dAs2d(child).train(child.training)
                setattr(parent, name, replacements[child])
            else:
                convert(child)

    convert(model)
    return len(replacements)


def prepare_for_device(model: nn.Module, device: torch.device | str) -> nn.Module:
    """On MPS, run 3-D convolutions as 2-D ones (see the module docstring); elsewhere return ``model`` unchanged."""
    if torch.device(device).type == "mps" and os.environ.get("INKSWEEP_MPS_NATIVE_CONV3D") != "1":
        conv3d_as_conv2d(model)
    return model
