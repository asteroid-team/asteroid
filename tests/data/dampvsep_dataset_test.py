import json
import os

import numpy as np
import pytest
import soundfile as sf
import torch

from asteroid.data import DAMPVSEPSinglesDataset

SAMPLE_RATE = 16000


@pytest.fixture
def damp_dir(tmp_path, monkeypatch):
    """One performance with a vocal, a background and an original mixture."""
    rng = np.random.default_rng(0)
    track = {"duration": 0.5, "scaler": 0.5, "vocal_start": 0.0, "background_start": 0.0}
    for name in ["vocal", "background", "original_mix"]:
        wav = 0.1 * rng.standard_normal(SAMPLE_RATE // 2)
        sf.write(str(tmp_path / f"{name}.wav"), wav, SAMPLE_RATE, subtype="FLOAT")
        track[name] = f"{name}.wav"
    # The metadata is read from the working directory
    monkeypatch.chdir(tmp_path)
    os.makedirs("metadata")
    with open(f"metadata/train_singles_sr{SAMPLE_RATE}.json", "w") as f:
        json.dump({"perf": track}, f)
    return tmp_path


def _read(path):
    return torch.from_numpy(sf.read(str(path), dtype="float32")[0])


@pytest.mark.parametrize("task, n_src", [("enh_vocal", 1), ("separation", 2)])
def test_remix_contains_all_sources(damp_dir, task, n_src):
    dataset = DAMPVSEPSinglesDataset(damp_dir, task, mixture="remix")
    mix, sources = dataset[0]
    vocal = 0.5 * _read(damp_dir / "vocal.wav")
    background = _read(damp_dir / "background.wav")

    torch.testing.assert_close(mix, vocal + background)
    assert sources.shape[0] == n_src
    torch.testing.assert_close(sources[0], vocal)


def test_original_mixture_is_unchanged(damp_dir):
    mix, sources = DAMPVSEPSinglesDataset(damp_dir, "enh_vocal", mixture="original")[0]
    torch.testing.assert_close(torch.as_tensor(mix), _read(damp_dir / "original_mix.wav"))
    assert sources.shape[0] == 1
