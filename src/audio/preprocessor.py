
from pathlib import Path
import soundfile as sf
import numpy as np
import torch
import torchaudio

from src.audio.validator import validate_audio

TARGET_SAMPLE_RATE = 16000
TARGET_PEAK = 0.95


def preprocess_audio(input_path, output_path):

    # Step 1: Validate original audio
    validate_audio(input_path)

    # Step 2: Load audio using SoundFile
    audio, original_sr = sf.read(
        input_path,
        dtype="float32",
        always_2d=True
    )

    # Step 3: Convert stereo to mono
    audio = np.mean(audio, axis=1)

    # Step 4: Convert audio into PyTorch tensor
    audio = torch.from_numpy(audio).unsqueeze(0)

    # Step 5: Resample using TorchAudio
    if original_sr != TARGET_SAMPLE_RATE:
        audio = torchaudio.functional.resample(
            audio,
            orig_freq=original_sr,
            new_freq=TARGET_SAMPLE_RATE
        )

    # Step 6: Convert tensor back to NumPy
    audio = audio.squeeze(0).numpy()

    # Step 7: Check audio integrity
    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio samples.")

    peak = np.max(np.abs(audio))

    if peak < 1e-6:
        raise ValueError("Audio is silent after conversion.")

    # Step 8: Normalize audio
    audio = TARGET_PEAK * audio / peak

    # Step 9: Create output folder
    output_path = Path(output_path)

    if Path(input_path).resolve() == output_path.resolve():
        raise ValueError("Cannot overwrite original audio.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 10: Save processed audio
    sf.write(
        output_path,
        audio,
        TARGET_SAMPLE_RATE,
        subtype="PCM_16"
    )

    print("Preprocessing completed successfully.")
    print("Original sample rate:", original_sr)
    print("Target sample rate:", TARGET_SAMPLE_RATE)
    print("Channels: 1")
    print("Duration:", round(
        len(audio) / TARGET_SAMPLE_RATE, 3
    ), "seconds")
    print("Output:", output_path)

    return str(output_path)
