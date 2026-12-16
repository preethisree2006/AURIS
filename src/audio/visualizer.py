
from pathlib import Path
import numpy as np
import soundfile as sf
import matplotlib

# Generate images without opening a GUI window
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.audio.validator import validate_audio


def load_waveform(file_path):

    validate_audio(file_path)

    audio, sample_rate = sf.read(
        file_path,
        dtype="float32",
        always_2d=True
    )

    # Convert to mono for visualization
    audio = np.mean(audio, axis=1)

    # Generate time values in seconds
    time = np.arange(len(audio)) / sample_rate

    return audio, sample_rate, time


def generate_waveform(
    original_path,
    processed_path,
    output_path
):

    original, original_sr, original_time = (
        load_waveform(original_path)
    )

    processed, processed_sr, processed_time = (
        load_waveform(processed_path)
    )

    # Create two waveform graphs
    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 7),
        sharex=True
    )

    fig.suptitle(
        "AURIS - Audio Waveform Comparison",
        fontsize=16,
        fontweight="bold"
    )

    # Original audio waveform
    axes[0].plot(
        original_time,
        original,
        color="royalblue",
        linewidth=0.7
    )

    axes[0].set_title(
        f"Original Audio - {original_sr} Hz"
    )

    axes[0].set_ylabel("Amplitude")
    axes[0].grid(alpha=0.3)

    # Preprocessed audio waveform
    axes[1].plot(
        processed_time,
        processed,
        color="seagreen",
        linewidth=0.7
    )

    axes[1].set_title(
        f"Preprocessed Audio - {processed_sr} Hz"
    )

    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(alpha=0.3)

    # Use identical amplitude scales
    for axis in axes:
        axis.set_ylim(-1.05, 1.05)

    plt.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save waveform as PNG
    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Waveform generated successfully.")
    print("Original sample rate:", original_sr)
    print("Processed sample rate:", processed_sr)
    print("Waveform saved:", output_path)

    return str(output_path)

