import torch
from torch.testing import assert_close
import pytest

from asteroid.dsp.overlap_add import LambdaOverlapAdd


@pytest.mark.parametrize("length", [1390, 8372])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("n_src", [1, 2])
@pytest.mark.parametrize("window", ["hann", None])
@pytest.mark.parametrize("window_size", [128])
@pytest.mark.parametrize("hop_size", [64])
def test_overlap_add(length, batch_size, n_src, window, window_size, hop_size):
    mix = torch.randn((batch_size, length)).reshape(batch_size, 1, -1)
    nnet = lambda x: x.unsqueeze(1).repeat(1, n_src, 1)
    oladd = LambdaOverlapAdd(nnet, n_src, window_size, hop_size, window)
    oladded = oladd(mix)
    assert_close(mix.repeat(1, n_src, 1), oladded)


@pytest.mark.parametrize("window", ["hann", None])
def test_overlap_add_multichannel(window):
    mix = torch.randn(3, 2, 237)
    nnet = torch.nn.Conv1d(2, 1, kernel_size=1, bias=False)
    oladd = LambdaOverlapAdd(nnet, n_src=1, window_size=64, window=window)

    assert_close(oladd(mix), nnet(mix))


@pytest.mark.parametrize("window", ["hann", "hamming", "blackman", "triang"])
@pytest.mark.parametrize("hop_size", [16, 32])
def test_overlap_add_window_gain(window, hop_size):
    # The identity network must be reconstructed for any window and hop size.
    mix = torch.randn(2, 1, 500)
    nnet = lambda x: x.unsqueeze(1)
    oladd = LambdaOverlapAdd(nnet, 1, 64, hop_size, window, reorder_chunks=False)
    assert_close(oladd(mix), mix)
