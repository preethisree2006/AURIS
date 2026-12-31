import json

import numpy as np
import pytest
import soundfile as sf

from src.integrity.hashing import (
    calculate_sha256,
    verify_hash
)

from src.integrity.features import (
    extract_file_features
)

from src.integrity.fingerprint import (
    generate_fingerprint
)

from src.integrity.comparator import (
    cosine_similarity,
    compare_fingerprints
)

from src.integrity.registry import (
    save_fingerprint,
    load_fingerprint
)

from src.integrity.verifier import (
    verify_audio_integrity
)


@pytest.fixture
def audio_file(tmp_path):
    sr = 16000

    time = np.arange(sr * 4) / sr

    audio = (
        0.3 * np.sin(2 * np.pi * 440 * time)
    )

    path = tmp_path / "sample.wav"

    sf.write(path, audio, sr)

    return path


@pytest.fixture
def reference_record(
    tmp_path,
    audio_file,
    monkeypatch
):
    monkeypatch.setenv(
        "AURIS_INTEGRITY_KEY",
        "module6-test-key"
    )

    fingerprint = generate_fingerprint(audio_file)

    path = tmp_path / "fingerprint.json"

    save_fingerprint(fingerprint, path)

    return path


def test_hash_length(audio_file):
    assert len(calculate_sha256(audio_file)) == 64


def test_hash_consistency(audio_file):
    assert (
        calculate_sha256(audio_file)
        == calculate_sha256(audio_file)
    )


def test_hash_verification(audio_file):
    assert verify_hash(
        audio_file,
        calculate_sha256(audio_file)
    )


def test_invalid_hash(audio_file):
    assert not verify_hash(
        audio_file,
        "invalid_hash"
    )


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        calculate_sha256("missing_audio.wav")


def test_feature_shape(audio_file):
    features = extract_file_features(audio_file)

    assert features.shape == (50,)


def test_finite_features(audio_file):
    features = extract_file_features(audio_file)

    assert np.all(np.isfinite(features))


def test_fingerprint_segments(audio_file):
    fingerprint = generate_fingerprint(audio_file)

    assert len(fingerprint["segments"]) == 2


def test_fingerprint_sample_rate(audio_file):
    fingerprint = generate_fingerprint(audio_file)

    assert fingerprint["sample_rate"] == 16000


def test_identical_similarity():
    score = cosine_similarity(
        [1, 2, 3],
        [1, 2, 3]
    )

    assert score == pytest.approx(1.0)


def test_different_similarity():
    assert cosine_similarity(
        [1, 0],
        [0, 1]
    ) == pytest.approx(0.0)


def test_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine_similarity([1, 2], [1])


def test_fingerprint_comparison(audio_file):
    fingerprint = generate_fingerprint(audio_file)

    result = compare_fingerprints(
        fingerprint,
        fingerprint
    )

    assert result["global_similarity"] == pytest.approx(
        1.0
    )


def test_registry_loading(reference_record):
    fingerprint = load_fingerprint(reference_record)

    assert fingerprint["filename"] == "sample.wav"


def test_metadata_tampering(reference_record):
    record = json.loads(
        reference_record.read_text()
    )

    record["fingerprint"]["filename"] = "modified.wav"

    reference_record.write_text(
        json.dumps(record)
    )

    with pytest.raises(ValueError):
        load_fingerprint(reference_record)


def test_exact_integrity(
    reference_record,
    audio_file
):
    result = verify_audio_integrity(
        reference_record,
        audio_file
    )

    assert result["status"] == "EXACT_MATCH"
    assert result["hash_match"] is True
    assert result["suspicious_segment_count"] == 0


def test_cropped_audio(
    reference_record,
    audio_file,
    tmp_path
):
    audio, sr = sf.read(audio_file)

    cropped = tmp_path / "cropped.wav"

    sf.write(cropped, audio[:sr * 2], sr)

    result = verify_audio_integrity(
        reference_record,
        cropped
    )

    assert result["hash_match"] is False

    assert result["duration_difference"] == pytest.approx(
        2.0
    )

    assert result["status"] in {
        "POTENTIALLY_MODIFIED",
        "LOW_SIMILARITY"
    }


def test_invalid_segment_duration(audio_file):
    with pytest.raises(ValueError):
        generate_fingerprint(
            audio_file,
            segment_seconds=0
        )