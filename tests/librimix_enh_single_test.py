import pytest

from asteroid.data.librimix_dataset import LibriMix


def test_enh_single_requires_one_source(tmp_path):
    metadata = tmp_path / "mixture_single.csv"
    metadata.write_text("mixture_path,source_1_path,length\nmixture.wav,source.wav,128\n")

    assert len(LibriMix(tmp_path, task="enh_single", n_src=1, segment=None)) == 1
    with pytest.raises(ValueError, match="enh_single.*n_src=1"):
        LibriMix(tmp_path, task="enh_single", n_src=2, segment=None)
