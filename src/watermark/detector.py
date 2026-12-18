import torch
import torchaudio

from src.watermark.model import (
    load_detector,
    DEVICE
)


def detect_watermark(audio_path, threshold=0.5):

    audio, sr = torchaudio.load(audio_path)

    audio = audio.mean(dim=0, keepdim=True)

    if sr != 16000:
        audio = torchaudio.functional.resample(
            audio, sr, 16000
        )

    audio = audio.unsqueeze(0).to(DEVICE)

    detector = load_detector()

    with torch.inference_mode():
        probability, message = detector.detect_watermark(
            audio,
            sample_rate=16000
        )

    probability = float(probability.mean().item())

    return {
        "detected": probability >= threshold,
        "probability": probability,
        "message": message.cpu().int().flatten().tolist()
    }