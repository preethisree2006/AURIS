
import numpy as np
import librosa
import soundfile as sf
import subprocess
import tempfile
from pathlib import Path


# 1. Noise Addition
def add_noise(audio, snr_db=20):
    rng = np.random.default_rng(42)

    signal_power = np.mean(audio ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))

    noise = rng.normal(
        0, np.sqrt(noise_power), audio.shape
    )

    return np.clip(audio + noise, -1, 1)


# 2. Audio Cropping
def crop_audio(audio, sr, seconds=2):
    samples = int(sr * seconds)

    if samples >= len(audio):
        raise ValueError("Audio is too short to crop")

    return audio[samples:]


# 3. Pitch Shifting
def change_pitch(audio, sr, steps=2):
    return librosa.effects.pitch_shift(
        audio, sr=sr, n_steps=steps
    )


# 4. Speed Modification
def change_speed(audio, rate=1.2):
    return librosa.effects.time_stretch(
        audio, rate=rate
    )


# 5. Volume Modification
def change_volume(audio, factor=0.5):
    return np.clip(audio * factor, -1, 1)


# 6. Audio Resampling
def resample_audio(audio, sr, target_sr=8000):
    modified = librosa.resample(
        audio,
        orig_sr=sr,
        target_sr=target_sr
    )

    return librosa.resample(
        modified,
        orig_sr=target_sr,
        target_sr=sr
    )


# 7. Silence Insertion
def insert_silence(audio, sr, seconds=1):
    position = len(audio) // 2
    silence = np.zeros(int(sr * seconds))

    return np.concatenate([
        audio[:position],
        silence,
        audio[position:]
    ])


# 8. Audio Replacement
def replace_audio(audio, sr, replacement, seconds=2):
    modified = audio.copy()
    start = len(audio) // 3

    length = min(
        int(sr * seconds),
        len(replacement),
        len(audio) - start
    )

    modified[start:start + length] = replacement[:length]

    return modified


# 9. MP3 Compression
def compress_audio(audio, sr, bitrate="64k"):
    with tempfile.TemporaryDirectory() as temp:
        input_path = Path(temp) / "input.wav"
        mp3_path = Path(temp) / "compressed.mp3"
        output_path = Path(temp) / "output.wav"

        sf.write(input_path, audio, sr, subtype="FLOAT")

        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(input_path),
            "-b:a", bitrate,
            str(mp3_path)
        ], check=True, capture_output=True)

        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(mp3_path),
            "-ar", str(sr),
            "-ac", "1",
            "-c:a", "pcm_f32le",
            str(output_path)
        ], check=True, capture_output=True)

        modified, _ = sf.read(output_path)

    return modified
