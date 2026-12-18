
from pathlib import Path
import math
import soundfile as sf
import torch
import torchaudio


def evaluate_codec(original_path, reconstructed_path, encoded_path):

    original, original_sr = torchaudio.load(str(original_path))
    reconstructed, reconstructed_sr = torchaudio.load(
        str(reconstructed_path)
    )

    if original_sr != reconstructed_sr:
        reconstructed = torchaudio.functional.resample(
            reconstructed,
            reconstructed_sr,
            original_sr
        )

    original = original.mean(dim=0)
    reconstructed = reconstructed.mean(dim=0)

    length = min(original.numel(), reconstructed.numel())

    original = original[:length]
    reconstructed = reconstructed[:length]

    noise = original - reconstructed

    mse = torch.mean(noise ** 2).item()

    signal_power = torch.mean(original ** 2).item()

    snr = 10 * math.log10(
        (signal_power + 1e-12) / (mse + 1e-12)
    )

    payload = torch.load(
        encoded_path,
        map_location="cpu",
        weights_only=True
    )

    original_size = Path(original_path).stat().st_size
    encoded_size = Path(encoded_path).stat().st_size

    nominal_bitrate = payload["bandwidth"] * 1000

    audio_info = sf.info(str(original_path))

    bit_depths = {
        "PCM_U8": 8,
        "PCM_S8": 8,
        "PCM_16": 16,
        "PCM_24": 24,
        "PCM_32": 32,
        "FLOAT": 32,
        "DOUBLE": 64
    }

    bit_depth = bit_depths.get(audio_info.subtype)

    if bit_depth is None:
        raise ValueError(
            f"Unsupported audio subtype: {audio_info.subtype}"
        )

    original_bitrate = (
        audio_info.samplerate
        * audio_info.channels
        * bit_depth
    )

    results = {
        "original_sample_rate": audio_info.samplerate,
        "original_channels": audio_info.channels,
        "original_bit_depth": bit_depth,
        "original_audio_subtype": audio_info.subtype,
        "duration_seconds": payload["duration"],
        "original_pcm_bitrate_kbps": original_bitrate / 1000,
        "nominal_codec_bitrate_kbps": payload["bandwidth"],
        "nominal_compression_ratio": (
            original_bitrate / nominal_bitrate
        ),
        "original_file_bytes": original_size,
        "encoded_file_bytes": encoded_size,
        "actual_file_size_ratio": original_size / encoded_size,
        "mse": mse,
        "snr_db": snr
    }

    return results


def calculate_ber(original_bits, extracted_bits):

    original = torch.as_tensor(original_bits).flatten()
    extracted = torch.as_tensor(extracted_bits).flatten()

    if original.numel() != extracted.numel():
        raise ValueError("Watermark bit lengths must match")

    if original.numel() == 0:
        raise ValueError("Watermark cannot be empty")

    if not torch.all((original == 0) | (original == 1)):
        raise ValueError("Original message must contain binary bits")

    if not torch.all((extracted == 0) | (extracted == 1)):
        raise ValueError("Extracted message must contain binary bits")

    errors = (original != extracted).sum().item()

    return errors / original.numel()
