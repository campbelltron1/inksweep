"""Apple GPU (MPS) support: the conv3d-as-conv2d rewrite equals nn.Conv3d, and device resolution prefers CUDA, then MPS."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inksweep.mps import Conv3dAs2d, conv3d_as_conv2d, prepare_for_device

CASES = [
    dict(in_channels=1, out_channels=8, kernel_size=3, padding=1, bias=False),
    dict(in_channels=4, out_channels=6, kernel_size=1, bias=False),
    dict(in_channels=3, out_channels=5, kernel_size=(7, 7, 7), stride=(1, 2, 2), padding=(3, 3, 3), bias=False),
    dict(in_channels=2, out_channels=3, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), bias=True),
    dict(in_channels=2, out_channels=3, kernel_size=(3, 1, 3), dilation=(2, 1, 1), padding=(2, 0, 1), bias=True),
]


@pytest.mark.parametrize("kw", CASES)
def test_conv3d_as_conv2d_matches_conv3d(kw):
    torch.manual_seed(0)
    conv = nn.Conv3d(**kw).double()
    x = torch.randn(2, kw["in_channels"], 9, 17, 19, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(Conv3dAs2d(conv)(x), conv(x), rtol=1e-10, atol=1e-10)


def test_conversion_swaps_nested_modules_and_keeps_weights():
    model = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.ReLU(), nn.Sequential(nn.Conv3d(4, 2, 1), nn.BatchNorm3d(2).eval()),
                          nn.Conv3d(2, 2, 3, groups=2, padding=1))
    x = torch.randn(1, 1, 5, 8, 8)
    with torch.no_grad():
        ref = model(x)
        assert conv3d_as_conv2d(model) == 2                # grouped conv3d is left alone
        assert torch.allclose(model(x), ref, atol=1e-5)
    assert sum(isinstance(m, Conv3dAs2d) for m in model.modules()) == 2


@pytest.mark.parametrize("bias_shape", [(1,), (0,), (2,), (), (1, 3), (3, 1, 1)])
def test_split_conv3d_rejects_invalid_bias_shape(bias_shape):
    model = nn.Sequential(nn.Conv3d(2, 3, 3))
    model[0].bias = nn.Parameter(torch.zeros(bias_shape))
    x = torch.randn(1, 2, 4, 4, 4)
    with pytest.raises(RuntimeError, match="bias"):
        model(x)
    assert conv3d_as_conv2d(model) == 1
    with pytest.raises(RuntimeError, match="bias"):
        model(x)


@pytest.mark.parametrize("out_channels", [1, 3])
def test_split_conv3d_accepts_vector_bias(out_channels):
    conv = nn.Conv3d(2, out_channels, 3)
    conv.bias = nn.Parameter(torch.randn(2 * out_channels)[::2])
    x = torch.randn(1, 2, 4, 4, 4)
    torch.testing.assert_close(Conv3dAs2d(conv)(x), conv(x))


def test_prepare_only_rewrites_on_mps(monkeypatch):
    model = nn.Sequential(nn.Conv3d(1, 1, 3))
    prepare_for_device(model, "cpu")
    assert isinstance(model[0], nn.Conv3d)
    monkeypatch.setenv("INKSWEEP_MPS_NATIVE_CONV3D", "1")
    prepare_for_device(model, torch.device("mps"))
    assert isinstance(model[0], nn.Conv3d)
    monkeypatch.delenv("INKSWEEP_MPS_NATIVE_CONV3D")
    prepare_for_device(model, torch.device("mps"))
    assert isinstance(model[0], Conv3dAs2d)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_conv3d_as_conv2d_on_mps_matches_cpu():
    torch.manual_seed(0)
    conv = nn.Conv3d(4, 8, 3, padding=1)
    x = torch.randn(2, 4, 8, 32, 32)
    with torch.no_grad():
        ref = conv(x)
        got = Conv3dAs2d(conv.to("mps"))(x.to("mps")).cpu()
    assert torch.allclose(got, ref, atol=1e-4)


def test_robust_mad_on_mps_is_bit_identical_to_cpu():
    if not torch.backends.mps.is_available():
        pytest.skip("needs an Apple GPU")
    import numpy as np

    from inksweep.readers.norm import RobustMadGPU

    rng = np.random.default_rng(0)
    patches = rng.integers(0, 256, (4, 17, 64, 64), dtype=np.uint8)
    patches[1] = 7                                       # constant patch: CPU fallback path
    norm = RobustMadGPU(17 * 64 * 64)
    cpu = norm(torch.from_numpy(patches))
    assert torch.equal(norm(torch.from_numpy(patches).to("mps")).cpu(), cpu)


def test_resolve_device(monkeypatch):
    from inksweep.sweep import resolve_device

    assert resolve_device("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto") == "mps"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_histograms_match_numpy_for_skewed_patches(device):
    import numpy as np

    from inksweep.readers.norm import _histograms

    rng = np.random.default_rng(1)
    flat = rng.integers(0, 256, (3, 5000), dtype=np.uint8)
    flat[1] = 0                                          # one grey value: the slow case for atomic adds
    flat[2, :4000] = 17
    ref = np.stack([np.bincount(r, minlength=256) for r in flat])
    assert np.array_equal(_histograms(torch.from_numpy(flat).to(device)).cpu().numpy(), ref)


def test_unbatched_input_and_subclasses():
    torch.manual_seed(0)
    conv = nn.Conv3d(2, 3, 3, padding=1).double()
    x = torch.randn(2, 5, 6, 7, dtype=torch.float64)            # [C, D, H, W]
    with torch.no_grad():
        assert torch.allclose(Conv3dAs2d(conv)(x), conv(x), rtol=1e-10, atol=1e-10)

    class Custom(nn.Conv3d):                                     # its own forward must survive
        def forward(self, x):
            return super().forward(x) * 2

    model = nn.Sequential(Custom(1, 1, 3))
    assert conv3d_as_conv2d(model) == 0 and type(model[0]) is Custom


def test_auto_says_when_it_falls_back_to_the_cpu(monkeypatch, caplog):
    from inksweep.sweep import resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with caplog.at_level("WARNING", logger="inksweep"):
        assert resolve_device("auto") == "cpu"
    assert "no CUDA or Apple GPU" in caplog.text


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
def test_conv3d_as_conv2d_preserves_autocast_dtype(dtype, bias):
    torch.manual_seed(0)
    conv = nn.Conv3d(2, 3, 3, padding=1, bias=bias)
    x = torch.randn(2, 2, 5, 6, 7)
    with torch.no_grad(), torch.autocast("cpu", dtype=dtype):
        expected = conv(x)
        actual = Conv3dAs2d(conv)(x)
    assert actual.dtype == expected.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize(
    ("dtype", "bias_dtype", "amp_dtype"),
    [
        (torch.float16, torch.float32, None),
        (torch.float32, torch.float16, None),
        (torch.float32, torch.float64, torch.float16),
        (torch.float64, torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("kernel_size", [1, 3])
def test_conv3d_as_conv2d_rejects_incompatible_bias_dtype(dtype, bias_dtype, amp_dtype, kernel_size):
    conv = nn.Conv3d(2, 3, kernel_size, dtype=dtype)
    conv.bias = nn.Parameter(conv.bias.to(bias_dtype))
    x = torch.randn(1, 2, 5, 5, 5, dtype=dtype)
    with torch.no_grad(), torch.autocast("cpu", dtype=amp_dtype, enabled=amp_dtype is not None):
        with pytest.raises(RuntimeError, match="bias"):
            conv(x)
        with pytest.raises(RuntimeError, match="bias"):
            Conv3dAs2d(conv)(x)


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kernel_size", [1, 3])
def test_conv3d_as_conv2d_accepts_castable_bias_dtype(bias_dtype, amp_dtype, kernel_size):
    torch.manual_seed(0)
    conv = nn.Conv3d(2, 3, kernel_size, dtype=torch.float16)
    conv.bias = nn.Parameter(conv.bias.to(bias_dtype))
    x = torch.randn(1, 2, 5, 5, 5, dtype=torch.float16)
    with torch.no_grad(), torch.autocast("cpu", dtype=amp_dtype):
        expected = conv(x)
        actual = Conv3dAs2d(conv)(x)
    assert actual.dtype == expected.dtype == amp_dtype
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
@pytest.mark.parametrize(("amp_dtype", "bias"), [(torch.float16, 1.0004), (torch.bfloat16, 1.003)])
@pytest.mark.parametrize("depth", [1, 3])
def test_split_conv3d_casts_bias_before_autocast_addition(device, amp_dtype, bias, depth):
    conv = nn.Conv3d(1, 1, (depth, 1, 1)).to(device)
    x = torch.ones(1, 1, 4, 2, 2, device=device)
    with torch.no_grad(), torch.autocast(device, dtype=amp_dtype):
        conv.weight.zero_()
        conv.weight[:, :, 0].fill_(-1)
        conv.bias.fill_(bias)
        torch.testing.assert_close(Conv3dAs2d(conv)(x), conv(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype", "operand", "rounded_product"),
    [(torch.float16, 1.01, 1.01953125), (torch.bfloat16, 1.01, 1.015625)],
)
def test_single_depth_tap_adds_bias_before_rounding(dtype, operand, rounded_product):
    conv = nn.Conv3d(1, 1, 1)
    with torch.no_grad():
        conv.weight.fill_(operand)
        conv.bias.fill_(-rounded_product)
        x = torch.full((1, 1, 2, 2, 2), operand)
        with torch.autocast("cpu", dtype=dtype):
            expected = conv(x)
            actual = Conv3dAs2d(conv)(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_mps_depth_padding_preserves_hecate_tile_planes():
    # Keep the affected spatial size while isolating depth padding from arithmetic.
    x = torch.ones(1, 1, 16, 256, 256)
    x[:, :, 1::2] = -2
    conv = nn.Conv3d(1, 1, (3, 1, 1), padding=(3, 0, 0), bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, :, 1] = 1
        expected = conv(x)
        actual = Conv3dAs2d(conv.to("mps"))(x.to("mps")).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("nested", [False, True])
def test_conversion_preserves_shared_convolution(nested):
    torch.manual_seed(0)
    conv = nn.Conv3d(2, 2, 3, padding=1)
    model = nn.Sequential(conv, nn.Sequential(conv) if nested else conv)
    x = torch.randn(1, 2, 5, 6, 7)
    with torch.no_grad():
        expected = model(x)
        assert conv3d_as_conv2d(model) == 1
        alias = model[1][0] if nested else model[1]
        assert isinstance(alias, Conv3dAs2d)
        assert model[0] is alias
        assert alias.weight is conv.weight
        assert alias.bias is conv.bias
        torch.testing.assert_close(model(x), expected)
        assert conv3d_as_conv2d(model) == 0


@pytest.mark.parametrize("hook_kind", ["forward_pre", "forward", "full_backward_pre", "full_backward", "backward"])
def test_conversion_preserves_hooked_conv3d(hook_kind):
    conv = nn.Conv3d(1, 1, 3, padding=1)
    model = nn.Sequential(conv, nn.Conv3d(1, 1, 1))
    calls = []
    handle = getattr(conv, f"register_{hook_kind}_hook")(lambda *args: calls.append(args[0]))
    assert conv3d_as_conv2d(model) == 1
    assert model[0] is conv
    assert isinstance(model[1], Conv3dAs2d)
    warning = pytest.warns(FutureWarning) if hook_kind == "backward" else nullcontext()
    with warning:
        model(torch.ones(1, 1, 3, 3, 3, requires_grad=True)).sum().backward()
    assert calls == [conv]
    handle.remove()
    assert conv3d_as_conv2d(model) == 1


def test_conversion_preserves_each_conv_training_mode():
    model = nn.Sequential(nn.Conv3d(1, 1, 1), nn.Conv3d(1, 1, 1)).eval()
    model[1].train()
    assert conv3d_as_conv2d(model) == 2
    assert [conv.training for conv in model] == [False, True]


@pytest.mark.parametrize("hook_kind", [
    "state_dict_pre", "state_dict_post", "load_state_dict_pre", "load_state_dict_post",
])
def test_conversion_preserves_state_dict_hooks(hook_kind):
    conv = nn.Conv3d(1, 1, 1)
    model = nn.Sequential(conv, nn.Conv3d(1, 1, 1))
    checkpoint = model.state_dict()
    calls = []

    def record_hook(module, *args):
        calls.append(module)

    handle = getattr(conv, f"register_{hook_kind}_hook")(record_hook)
    conv3d_as_conv2d(model)
    if hook_kind.startswith("load"):
        model.load_state_dict(checkpoint)
    else:
        model.state_dict()
    assert calls == [conv]
    assert model[0] is conv
    assert isinstance(model[1], Conv3dAs2d)

    handle.remove()
    assert conv3d_as_conv2d(model) == 1
    assert isinstance(model[0], Conv3dAs2d)
    model.load_state_dict(checkpoint)
    assert list(model.state_dict()) == list(checkpoint)
    assert calls == [conv]


@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.parametrize("value", [None, 2.0])
def test_conversion_retains_layers_with_registered_buffers(persistent, value):
    conv = nn.Conv3d(1, 1, 1)
    calibration = None if value is None else torch.tensor([value])
    conv.register_buffer("calibration", calibration, persistent=persistent)
    plain = nn.Conv3d(1, 1, 1)
    model = nn.Sequential(nn.Sequential(conv), plain)
    checkpoint = model.state_dict()

    assert conv3d_as_conv2d(model) == 1
    assert model[0][0] is conv
    assert model[0][0].calibration is calibration
    assert isinstance(model[1], Conv3dAs2d)
    assert tuple(model.state_dict()) == tuple(checkpoint)
    assert ("0.0.calibration" in checkpoint) is (persistent and value is not None)
    model.load_state_dict(checkpoint, strict=True)
    model.to(dtype=torch.float64)
    if value is not None:
        assert conv.calibration.dtype == torch.float64


@pytest.mark.parametrize("has_value", [False, True])
def test_conversion_retains_layers_with_extra_parameters(has_value):
    conv = nn.Conv3d(1, 1, 1, bias=False)
    calibration = nn.Parameter(torch.ones(1)) if has_value else None
    conv.register_parameter("calibration", calibration)
    model = nn.Sequential(conv, nn.Conv3d(1, 1, 1, bias=False))
    checkpoint = model.state_dict()

    assert conv3d_as_conv2d(model) == 1
    assert model[0] is conv
    assert model[0].calibration is calibration
    assert isinstance(model[1], Conv3dAs2d)
    assert tuple(model.state_dict()) == tuple(checkpoint)
    model.load_state_dict(checkpoint, strict=True)


@pytest.mark.parametrize("child", [None, nn.Linear(1, 1)])
def test_conversion_retains_layers_with_registered_children(child):
    conv = nn.Conv3d(1, 1, 1)
    conv.add_module("projection", child)
    model = nn.Sequential(conv, nn.Conv3d(1, 1, 1))
    checkpoint = model.state_dict()

    assert conv3d_as_conv2d(model) == 1
    assert model[0] is conv
    assert model[0].projection is child
    assert isinstance(model[1], Conv3dAs2d)
    assert tuple(model.state_dict()) == tuple(checkpoint)
    model.load_state_dict(checkpoint, strict=True)


@pytest.mark.parametrize("bound", [False, True])
def test_conversion_retains_instance_forward_override(bound):
    from types import MethodType

    conv = nn.Conv3d(1, 1, 1, bias=False)
    if bound:
        conv.forward = MethodType(lambda self, x: x + 3, conv)
    else:
        conv.forward = lambda x: x + 3
    model = nn.Sequential(conv, nn.Conv3d(1, 1, 1, bias=False))
    x = torch.zeros(1, 1, 2, 3, 4)

    assert conv3d_as_conv2d(model) == 1
    assert model[0] is conv
    assert isinstance(model[1], Conv3dAs2d)
    torch.testing.assert_close(model[0](x), x + 3)


def test_unhashable_container():
    class Block(nn.Sequential):
        __hash__ = None

    model = Block(nn.Conv3d(1, 1, 1))
    assert conv3d_as_conv2d(model) == 1
    assert isinstance(model[0], Conv3dAs2d)
