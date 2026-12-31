import librosa
import numpy as np


SAMPLE_RATE = 16000


def load_audio(file_path):
    audio, sr = librosa.load(
        file_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Invalid audio samples")

    return audio, sr


def extract_features(audio, sr):
    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) < 2048:
        audio = np.pad(
            audio,
            (0, 2048 - len(audio))
        )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=20
    )

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr
    ) / sr

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sr
    ) / sr

    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sr
    ) / sr

    zcr = librosa.feature.zero_crossing_rate(audio)

    rms = librosa.feature.rms(y=audio)

    features = np.vstack([
        mfcc / 100.0,
        centroid,
        bandwidth,
        rolloff,
        zcr,
        rms
    ])

    vector = np.concatenate([
        np.mean(features, axis=1),
        np.std(features, axis=1)
    ])

    return vector.astype(np.float32)


def extract_file_features(file_path):
    audio, sr = load_audio(file_path)
    return extract_features(audio, sr)
    