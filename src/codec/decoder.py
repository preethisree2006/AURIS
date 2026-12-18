
from pathlib import Path

import torch
import torchaudio

from src.codec.model import load_codec


def decode_audio(encoded_path, output_path):

    payload = torch.load(
        encoded_path,
        map_location="cpu",
        weights_only=True
    )

    model = load_codec(payload["bandwidth"])

    with torch.inference_mode():
        waveform = model.decode(payload["frames"])

    waveform = waveform.squeeze(0)

    waveform = waveform[..., :payload["codec_samples"]]

    target_sr = payload["original_sample_rate"]

    if model.sample_rate != target_sr:
        waveform = torchaudio.functional.resample(
            waveform,
            model.sample_rate,
            target_sr
        )

    waveform = waveform[..., :payload["original_samples"]]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torchaudio.save(
        str(output_path),
        waveform.clamp(-1, 1),
        target_sr,
        encoding="PCM_S",
        bits_per_sample=16
    )

    print("Decoding completed successfully")
    print("Reconstructed sample rate:", target_sr)
    print("Reconstructed shape:", waveform.shape)
    print("Saved to:", output_path)

    return waveform, target_sr
