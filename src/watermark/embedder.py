from pathlib import Path

import torch
import torchaudio

from src.watermark.model import (
    load_generator,
    DEVICE
)


def embed_watermark(input_path, output_path, message):

    audio, sr = torchaudio.load(input_path)

    audio = audio.mean(dim=0, keepdim=True)

    if sr != 16000:
        audio = torchaudio.functional.resample(
            audio, sr, 16000
        )

    audio = audio.unsqueeze(0).to(DEVICE)
    message = message.to(DEVICE)

    generator = load_generator()

    with torch.inference_mode():
        watermark = generator.get_watermark(
            audio,
            sample_rate=16000,
            message=message
        )

        watermarked_audio = audio + watermark

    watermarked_audio = watermarked_audio.clamp(-1, 1)

    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torchaudio.save(
        str(output_path),
        watermarked_audio.squeeze(0).cpu(),
        16000
    )

    return str(output_path)