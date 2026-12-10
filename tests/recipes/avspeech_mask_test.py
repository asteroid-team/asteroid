import runpy
from pathlib import Path

import torch


def test_complex_mask_compression():
    model = Path(__file__).resolve().parents[2] / "egs/avspeech/looking-to-listen/model.py"
    recipe = runpy.run_path(str(model))
    mask = torch.tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0], requires_grad=True)
    compressed = recipe["cRM_tanh_compress"](mask, K=4, C=0.5)

    torch.testing.assert_close(compressed[[0, -1]], torch.tensor([-4.0, 4.0]))
    recovered = recipe["cRM_tanh_recover"](compressed[1:-1], K=4, C=0.5)
    torch.testing.assert_close(recovered, mask[1:-1])

    compressed.sum().backward()
    torch.testing.assert_close(mask.grad, 1 - (compressed.detach() / 4).square())
