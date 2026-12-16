
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import soundfile as sf
import numpy as np

from src.audio.validator import validate_audio


def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(65536), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def extract_metadata(file_path):

    validate_audio(file_path)

    path = Path(file_path)

    info = sf.info(path)

    audio, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True
    )

    peak = np.max(np.abs(audio))

    rms = np.sqrt(
        np.mean(np.square(audio))
    )

    metadata = {
        "filename": path.name,
        "file_format": info.format,
        "encoding": info.subtype,
        "sample_rate": sample_rate,
        "channels": info.channels,
        "duration_seconds": round(
            info.duration, 4
        ),
        "total_frames": info.frames,
        "file_size_bytes": path.stat().st_size,
        "peak_amplitude": round(float(peak), 6),
        "rms_amplitude": round(float(rms), 6),
        "sha256": calculate_sha256(path),
        "extracted_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    return metadata


def save_metadata(
    original_path,
    processed_path,
    output_path
):

    original = extract_metadata(original_path)
    processed = extract_metadata(processed_path)

    report = {
        "project": "AURIS",
        "module": "Audio Preprocessing",
        "original_audio": original,
        "preprocessed_audio": processed,
        "comparison": {
            "sample_rate_changed": (
                original["sample_rate"]
                != processed["sample_rate"]
            ),
            "channels_changed": (
                original["channels"]
                != processed["channels"]
            ),
            "duration_difference_seconds": round(
                abs(
                    original["duration_seconds"]
                    - processed["duration_seconds"]
                ), 4
            ),
            "hash_changed": (
                original["sha256"]
                != processed["sha256"]
            )
        }
    }

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path, "w", encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("Metadata extracted successfully.")
    print("Report saved:", output_path)

    return report
