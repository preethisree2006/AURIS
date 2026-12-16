
from pathlib import Path
import soundfile as sf
import numpy as np

# Audio validation settings
SUPPORTED_FORMATS = {".wav", ".mp3"}
MAX_FILE_SIZE = 25 * 1024 * 1024
MIN_DURATION = 1
MAX_DURATION = 60


def validate_audio(file_path):

    path = Path(file_path)

    # Check whether the file exists
    if not path.is_file():
        raise ValueError("Audio file does not exist.")

    # Check audio format
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported audio format.")

    # Check file size
    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError("Audio file exceeds 25 MB.")

    # Read audio information
    try:
        info = sf.info(path)
    except Exception as error:
        raise ValueError(
            "Invalid or corrupted audio file."
        ) from error

    # Check audio duration
    if not MIN_DURATION <= info.duration <= MAX_DURATION:
        raise ValueError(
            "Audio duration must be between 1 and 60 seconds."
        )

    # Load audio samples
    audio, sample_rate = sf.read(
        path,
        dtype="float32",
        always_2d=True
    )

    # Check invalid samples
    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio samples.")

    # Check silent audio
    if audio.size == 0 or np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Audio is silent or empty.")

    # Return audio information
    return {
        "filename": path.name,
        "format": path.suffix.lower(),
        "sample_rate": sample_rate,
        "channels": audio.shape[1],
        "duration": round(info.duration, 3),
        "file_size_bytes": path.stat().st_size,
        "status": "valid"
    }
