
from pathlib import Path

import torch
import torchaudio
from encodec.utils import convert_audio

from src.codec.model import load_codec


def encode_audio(input_path, output_path, bandwidth=6.0):

    model = load_codec(bandwidth)

    waveform, sample_rate = torchaudio.load(str(input_path))

    original_samples = waveform.shape[-1]

    waveform = convert_audio(
        waveform,
        sample_rate,
        model.sample_rate,
        model.channels
    )

    waveform = waveform.unsqueeze(0)

    with torch.inference_mode():
        encoded_frames = model.encode(waveform)

    frames = [
        (
            codes.cpu(),
            scale.cpu() if scale is not None else None
        )
        for codes, scale in encoded_frames
    ]

    payload = {
        "frames": frames,
        "original_sample_rate": sample_rate,
        "original_samples": original_samples,
        "codec_sample_rate": model.sample_rate,
        "codec_samples": waveform.shape[-1],
        "bandwidth": bandwidth,
        "duration": original_samples / sample_rate
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(payload, output_path)

    print("Encoding completed successfully")
    print("Original sample rate:", sample_rate)
    print("Codec sample rate:", model.sample_rate)
    print("Bandwidth:", bandwidth, "kbps")
    print("Encoded shape:", frames[0][0].shape)
    print("Saved to:", output_path)

    return payload
