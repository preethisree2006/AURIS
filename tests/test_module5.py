
import numpy as np
import soundfile as sf
import pytest

from src.tamper.attacks import (
    add_noise,
    crop_audio,
    change_pitch,
    change_speed,
    change_volume,
    resample_audio,
    insert_silence,
    replace_audio,
    compress_audio
)

from src.tamper.simulator import simulate_tampering

from src.tamper.evaluator import (
    calculate_ber,
    evaluate_tampering
)


SR = 16000


@pytest.fixture
def audio():

    t = np.arange(SR * 4) / SR

    return 0.3 * np.sin(
        2 * np.pi * 440 * t
    )


def test_01_noise(audio):

    modified = add_noise(audio)

    assert len(modified) == len(audio)
    assert not np.allclose(audio, modified)


def test_02_cropping(audio):

    modified = crop_audio(audio, SR, 2)

    assert len(modified) == SR * 2


def test_03_invalid_cropping(audio):

    with pytest.raises(ValueError):
        crop_audio(audio, SR, 10)


def test_04_pitch(audio):

    modified = change_pitch(audio, SR)

    assert len(modified) == len(audio)
    assert not np.allclose(audio, modified)


def test_05_speed(audio):

    modified = change_speed(audio, 1.2)

    assert len(modified) < len(audio)


def test_06_volume(audio):

    modified = change_volume(audio, 0.5)

    assert np.allclose(
        modified, audio * 0.5
    )


def test_07_resampling(audio):

    modified = resample_audio(audio, SR)

    assert len(modified) == len(audio)
    assert np.all(np.isfinite(modified))


def test_08_silence(audio):

    modified = insert_silence(audio, SR, 1)

    position = len(audio) // 2

    assert len(modified) == len(audio) + SR

    assert np.allclose(
        modified[position:position + SR], 0
    )


def test_09_replacement(audio):

    replacement = np.zeros(SR * 2)

    modified = replace_audio(
        audio, SR, replacement
    )

    assert len(modified) == len(audio)

    assert not np.allclose(
        audio, modified
    )


def test_10_compression(audio):

    modified = compress_audio(audio, SR)

    assert len(modified) > 0
    assert np.all(np.isfinite(modified))


def test_11_perfect_ber():

    assert calculate_ber(
        [1, 0, 1, 1],
        [1, 0, 1, 1]
    ) == 0.0


def test_12_partial_ber():

    assert calculate_ber(
        [1, 0, 1, 1],
        [1, 0, 1, 0]
    ) == 0.25


def test_13_invalid_ber():

    with pytest.raises(ValueError):

        calculate_ber(
            [1, 0, 1, 1],
            [1, 0]
        )


def test_14_original_unchanged(audio):

    original = audio.copy()

    add_noise(audio)
    crop_audio(audio, SR)
    change_volume(audio)
    insert_silence(audio, SR)

    replace_audio(
        audio, SR, np.zeros(SR * 2)
    )

    assert np.array_equal(audio, original)


def test_15_complete_simulator(audio, tmp_path):

    input_path = tmp_path / "input.wav"

    replacement_path = (
        tmp_path / "replacement.wav"
    )

    sf.write(
        input_path, audio, SR,
        subtype="FLOAT"
    )

    sf.write(
        replacement_path, audio[::-1], SR,
        subtype="FLOAT"
    )

    output_dir = tmp_path / "tampered"

    results = simulate_tampering(
        input_path,
        output_dir,
        replacement_path
    )

    assert len(results) == 9

    assert len(
        list(output_dir.glob("*.wav"))
    ) == 9

    for path in output_dir.glob("*.wav"):

        info = sf.info(path)

        assert info.samplerate == SR
        assert info.channels == 1
        assert info.subtype == "FLOAT"


def test_16_evaluator_success(monkeypatch):

    expected = [1, 0] * 8

    def mock_detector(path):

        return {
            "detected": True,
            "probability": 0.99,
            "message": expected.copy()
        }

    monkeypatch.setattr(
        "src.tamper.evaluator.detect_watermark",
        mock_detector
    )

    results = evaluate_tampering(
        [{"attack": "noise", "file": "test.wav"}],
        expected
    )

    assert results[0]["message_verified"] is True
    assert results[0]["bit_error_rate"] == 0.0


def test_17_evaluator_detection_failure(monkeypatch):

    def mock_detector(path):

        return {
            "detected": False,
            "probability": 0.01,
            "message": None
        }

    monkeypatch.setattr(
        "src.tamper.evaluator.detect_watermark",
        mock_detector
    )

    results = evaluate_tampering(
        [{"attack": "pitch", "file": "test.wav"}],
        [1, 0] * 8
    )

    assert results[0]["message_verified"] is False
    assert results[0]["bit_error_rate"] is None
