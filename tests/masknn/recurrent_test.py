import pytest
import torch
from torch.testing import assert_close
from asteroid.masknn import recurrent as rec


@pytest.mark.parametrize("mask_act", ["relu", "softmax"])
@pytest.mark.parametrize("out_chan", [None, 10])
@pytest.mark.parametrize("hop_size", [None, 5])
@pytest.mark.parametrize("use_mulcat", [True, False])
def test_dprnn(mask_act, out_chan, hop_size, use_mulcat):
    in_chan, n_src = 20, 2
    model = rec.DPRNN(
        in_chan=in_chan,
        n_src=n_src,
        mask_act=mask_act,
        chunk_size=20,
        n_repeats=2,
        bn_chan=10,
        hid_size=11,
        out_chan=out_chan,
        hop_size=hop_size,
        use_mulcat=use_mulcat,
    )
    batch, n_frames = 2, 78
    inp = torch.randn(batch, in_chan, n_frames)
    out = model(inp)
    _ = model.get_config()
    out_chan = out_chan if out_chan else in_chan
    assert out.shape == (batch, n_src, out_chan, n_frames)


@pytest.mark.parametrize("n_src", [2, 3])
@pytest.mark.parametrize("out_chan", [None, 10])
def test_dprnn_softmax_over_sources(n_src, out_chan):
    model = rec.DPRNN(
        20,
        n_src,
        out_chan=out_chan,
        bn_chan=10,
        hid_size=11,
        chunk_size=20,
        n_repeats=1,
        mask_act="softmax",
    )
    masks = model(torch.randn(2, 20, 78))
    assert_close(masks.sum(1), torch.ones(2, out_chan or 20, 78))


@pytest.mark.parametrize("n_src", [2, 3])
@pytest.mark.parametrize("out_chan", [None, 10])
@pytest.mark.parametrize("bidirectional", [True, False])
def test_lstm_masker_softmax_over_sources(n_src, out_chan, bidirectional):
    model = rec.LSTMMasker(
        20,
        n_src,
        out_chan=out_chan,
        n_layers=2,
        hid_size=11,
        mask_act="softmax",
        bidirectional=bidirectional,
    )
    masks = model(torch.randn(2, 20, 78))
    assert masks.shape == (2, n_src, out_chan or 20, 78)
    assert_close(masks.sum(1), torch.ones(2, out_chan or 20, 78))


@pytest.mark.parametrize("rnn_type", ["LSTM", "GRU", "RNN"])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_res_rnn(rnn_type, dropout):
    n_units, n_layers = 20, 3
    model = rec.StackedResidualRNN(
        rnn_type, n_units, n_layers=n_layers, dropout=dropout, bidirectional=False
    )
    batch, n_frames = 2, 78
    inp = torch.randn(batch, n_frames, n_units)
    out = model(inp)
    assert out.shape == (batch, n_frames, n_units)


@pytest.mark.parametrize("rnn_type", ["LSTM", "GRU", "RNN"])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_res_birnn(rnn_type, dropout):
    n_units, n_layers = 20, 3
    model = rec.StackedResidualBiRNN(
        rnn_type, n_units, n_layers=n_layers, dropout=dropout, bidirectional=True
    )
    batch, n_frames = 2, 78
    inp = torch.randn(batch, n_frames, n_units)
    out = model(inp)
    assert out.shape == (batch, n_frames, 2 * n_units)
