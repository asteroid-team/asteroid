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


@pytest.mark.parametrize("window_size,hop_size", [(128, 48), (100, 30)])
def test_overlap_add_hop_not_dividing_window(window_size, hop_size):
    # Without a window, overlap-add of an identity network must reconstruct
    # the input for any hop, including hops that do not divide the window.
    mix = torch.randn(2, 1, 1000)
    nnet = lambda x: x.unsqueeze(1)
    oladd = LambdaOverlapAdd(nnet, 1, window_size, hop_size, window=None)
    assert_close(oladd(mix), mix)


@pytest.mark.parametrize("chunk_size,hop_size", [(10, 3), (16, 6), (8, 8)])
def test_dual_path_fold_unfold_identity(chunk_size, hop_size):
    from asteroid.dsp.overlap_add import DualPathProcessing

    processing = DualPathProcessing(chunk_size, hop_size)
    x = torch.randn(2, 3, 100)
    assert_close(processing.fold(processing.unfold(x)), x)
