import torch
import torchaudio


def load_audio(path):

    audio, sr = torchaudio.load(path)

    audio = audio.mean(dim=0, keepdim=True)

    if sr != 16000:
        audio = torchaudio.functional.resample(
            audio, sr, 16000
        )

    return audio


def evaluate_quality(original_path, watermarked_path):

    original = load_audio(original_path)
    watermarked = load_audio(watermarked_path)

    if original.shape != watermarked.shape:
        raise ValueError("Audio lengths do not match")

    noise = original - watermarked

    signal_power = torch.mean(original ** 2)
    noise_power = torch.mean(noise ** 2)

    snr = 10 * torch.log10(
        (signal_power + 1e-12) /
        (noise_power + 1e-12)
    )

    mse = torch.mean(noise ** 2)

    return {
        "snr_db": float(snr.item()),
        "mse": float(mse.item()),
        "duration_seconds": original.shape[-1] / 16000
    }