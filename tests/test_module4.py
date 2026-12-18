
import pytest
import torch
import torchaudio

from src.codec.model import load_codec
from src.codec.encoder import encode_audio
from src.codec.decoder import decode_audio
from src.codec.evaluator import evaluate_codec, calculate_ber


def test_model_initialization():
    model = load_codec(6.0)

    assert model.sample_rate == 24000
    assert model.channels == 1


def test_invalid_bandwidth():
    with pytest.raises(ValueError):
        load_codec(5.0)


def test_perfect_ber():
    assert calculate_ber(
        [1, 0, 1, 0],
        [1, 0, 1, 0]
    ) == 0.0


def test_partial_ber():
    assert calculate_ber(
        [1, 0, 1, 0],
        [1, 0, 0, 0]
    ) == 0.25


def test_invalid_ber_length():
    with pytest.raises(ValueError):
        calculate_ber([1, 0], [1])


def test_codec_pipeline(tmp_path):

    original = tmp_path / "original.wav"
    encoded = tmp_path / "encoded.pt"
    reconstructed = tmp_path / "reconstructed.wav"

    sample_rate = 16000

    time = torch.arange(sample_rate) / sample_rate

    waveform = (
        0.1 * torch.sin(2 * torch.pi * 440 * time)
    ).unsqueeze(0)

    torchaudio.save(
        str(original),
        waveform,
        sample_rate
    )

    encode_audio(original, encoded, 6.0)
    decode_audio(encoded, reconstructed)

    assert encoded.exists()
    assert reconstructed.exists()

    restored, restored_sr = torchaudio.load(
        str(reconstructed)
    )

    assert restored_sr == sample_rate
    assert restored.shape == waveform.shape
    assert torch.isfinite(restored).all()

    results = evaluate_codec(
        original,
        reconstructed,
        encoded
    )

    assert results["mse"] >= 0
    assert results["nominal_codec_bitrate_kbps"] == 6.0
