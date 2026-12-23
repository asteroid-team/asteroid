import pytest
import torch
from torch import nn

from asteroid.masknn import norms


@pytest.mark.parametrize("norm_str", ["gLN", "cLN", "cgLN", "bN", "fgLN"])
@pytest.mark.parametrize("channel_size", [8, 128, 4])
def test_norms(norm_str, channel_size):
    norm_layer = norms.get(norm_str)
    # Use get on the class
    out_from_get = norms.get(norm_layer)
    assert out_from_get == norm_layer
    # Use get on the instance
    norm_layer = norm_layer(channel_size)
    out_from_get = norms.get(norm_layer)
    assert out_from_get == norm_layer

    # Test forward
    inp = torch.randn(4, channel_size, 12)
    out = norm_layer(inp)
    assert not torch.isnan(out).any()


def test_cumln_large_offset():
    # Activations with a large offset relative to their variance used to
    # make the cumulative variance negative (cancellation in
    # E[x^2] - E[x]^2), so the output was NaN. CumLN is shift-invariant,
    # so the output should match the unshifted input.
    torch.manual_seed(0)
    inp = torch.randn(2, 8, 100) * 0.01
    layer = norms.CumLN(8)
    out = layer(inp)
    out_shifted = layer(inp + 100.0)
    assert torch.isfinite(out_shifted).all()
    torch.testing.assert_close(out_shifted, out, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("wrong", ["wrong_string", 12, object()])
def test_get_errors(wrong):
    with pytest.raises(ValueError):
        # Should raise for anything not a Optimizer instance + unknown string
        norms.get(wrong)


def test_get_none():
    assert norms.get(None) is None


def test_register():
    class Custom(nn.Module):
        def __init__(self):
            super().__init__()

    norms.register_norm(Custom)
    cls = norms.get("Custom")
    assert cls == Custom

    with pytest.raises(ValueError):
        norms.register_norm(norms.CumLN)
