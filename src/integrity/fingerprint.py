from pathlib import Path

from src.integrity.hashing import calculate_sha256
from src.integrity.features import (
    load_audio,
    extract_features
)


def generate_fingerprint(file_path, segment_seconds=2.0):
    if segment_seconds <= 0:
        raise ValueError("Segment duration must be positive")

    audio, sr = load_audio(file_path)

    segment_samples = max(
        1,
        int(segment_seconds * sr)
    )

    global_features = extract_features(audio, sr)

    segments = []

    for start in range(0, len(audio), segment_samples):
        end = min(
            start + segment_samples,
            len(audio)
        )

        segment = audio[start:end]

        features = extract_features(segment, sr)

        segments.append({
            "start_seconds": start / sr,
            "end_seconds": end / sr,
            "features": features.tolist()
        })

    return {
        "version": 1,
        "filename": Path(file_path).name,
        "sha256": calculate_sha256(file_path),
        "sample_rate": sr,
        "duration_seconds": len(audio) / sr,
        "segment_seconds": segment_seconds,
        "global_features": global_features.tolist(),
        "segments": segments
    }