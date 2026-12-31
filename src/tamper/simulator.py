
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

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


def simulate_tampering(
    input_path,
    output_dir="data/tampered",
    replacement_path=None
):
    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    audio, sr = librosa.load(
        input_path, sr=None, mono=True
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    name = input_path.stem

    attacks = {
        "noise": (
            lambda: add_noise(audio, 20),
            {"snr_db": 20}
        ),

        "cropped": (
            lambda: crop_audio(audio, sr, 2),
            {"removed_seconds": 2}
        ),

        "pitch": (
            lambda: change_pitch(audio, sr, 2),
            {"semitones": 2}
        ),

        "speed": (
            lambda: change_speed(audio, 1.2),
            {"rate": 1.2}
        ),

        "volume": (
            lambda: change_volume(audio, 0.5),
            {"factor": 0.5}
        ),

        "resampled": (
            lambda: resample_audio(audio, sr, 8000),
            {"intermediate_sample_rate": 8000}
        ),

        "silence": (
            lambda: insert_silence(audio, sr, 1),
            {"inserted_seconds": 1}
        ),

        "compressed": (
            lambda: compress_audio(audio, sr, "64k"),
            {"bitrate": "64k"}
        )
    }

    if replacement_path:
        replacement, _ = librosa.load(
            replacement_path, sr=sr, mono=True
        )

        start = len(audio) // 3

        length = min(
            int(sr * 2),
            len(replacement),
            len(audio) - start
        )

        attacks["replaced"] = (
            lambda: replace_audio(
                audio, sr, replacement, 2
            ),
            {
                "start_sample": start,
                "start_seconds": start / sr,
                "end_seconds": (start + length) / sr,
                "replaced_seconds": length / sr,
                "replacement_source": str(replacement_path)
            }
        )

    results = []

    for attack_name, (operation, parameters) in attacks.items():

        modified = operation()

        output_path = output_dir / (
            f"{name}_{attack_name}.wav"
        )

        sf.write(
            output_path,
            np.clip(modified, -1, 1),
            sr,
            subtype="FLOAT"
        )

        results.append({
            "attack": attack_name,
            "parameters": parameters,
            "file": str(output_path),
            "sample_rate": sr,
            "original_duration": len(audio) / sr,
            "modified_duration": len(modified) / sr
        })

        print(f"Created: {output_path}")

    return results
