import os

os.environ["TORCH_COMPILE_DISABLE"] = "1"

import math
import pytest
from pathlib import Path

from src.watermark.message import (
    generate_message,
    message_to_string
)

from src.watermark.model import (
    load_generator,
    load_detector
)

from src.watermark.detector import detect_watermark
from src.watermark.extractor import verify_message
from src.watermark.evaluator import evaluate_quality
from src.watermark.embedder import embed_watermark


ORIGINAL = Path(
    "data/preprocessed/sample_01_processed.wav"
)


def test_message_shape():

    message = generate_message()

    assert tuple(message.shape) == (1, 16)


def test_message_binary_values():

    message = generate_message()

    assert all(
        bit in [0, 1]
        for bit in message.flatten().tolist()
    )


def test_message_string():

    message = generate_message()

    result = message_to_string(message)

    assert len(result) == 16
    assert set(result).issubset({"0", "1"})


def test_generator_loading():

    generator = load_generator()

    assert generator is not None


def test_detector_loading():

    detector = load_detector()

    assert detector is not None


@pytest.mark.skipif(
    not ORIGINAL.exists(),
    reason="Preprocessed sample audio is missing"
)
def test_original_audio_detection():

    result = detect_watermark(str(ORIGINAL))

    assert result["detected"] is False


@pytest.mark.skipif(
    not ORIGINAL.exists(),
    reason="Preprocessed sample audio is missing"
)
def test_complete_watermark_pipeline(tmp_path):

    message = generate_message()

    output = tmp_path / "test_watermarked.wav"

    embed_watermark(
        str(ORIGINAL),
        str(output),
        message
    )

    assert output.exists()

    verification = verify_message(
        str(output),
        message.flatten().tolist()
    )

    assert verification["watermark_detected"] is True
    assert verification["bit_errors"] == 0
    assert verification["bit_error_rate"] == 0.0
    assert verification["message_verified"] is True

    quality = evaluate_quality(
        str(ORIGINAL),
        str(output)
    )

    assert math.isfinite(quality["snr_db"])
    assert quality["mse"] >= 0
    assert quality["duration_seconds"] > 0