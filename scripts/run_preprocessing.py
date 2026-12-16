
from pathlib import Path
from datetime import datetime
import argparse
import sys

from src.audio.validator import validate_audio
from src.audio.preprocessor import preprocess_audio
from src.audio.metadata import save_metadata
from src.audio.visualizer import generate_waveform


def run_pipeline(input_path):

    input_path = Path(input_path)

    print("\n" + "=" * 60)
    print("AURIS - COMPLETE AUDIO PREPROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Audio validation
    print("\n[1/4] Validating audio...")

    validation = validate_audio(input_path)

    print("Validation:", validation["status"])
    print("Input file:", input_path.name)

    # Prepare output locations
    filename = input_path.stem

    processed_path = Path(
        "data/preprocessed"
    ) / f"{filename}_processed.wav"

    metadata_path = Path(
        "outputs/metadata"
    ) / f"{filename}.json"

    waveform_path = Path(
        "outputs/waveforms"
    ) / f"{filename}.png"

    # Step 2: Audio preprocessing
    print("\n[2/4] Preprocessing audio...")

    preprocess_audio(
        input_path,
        processed_path
    )

    # Step 3: Metadata extraction
    print("\n[3/4] Extracting metadata...")

    save_metadata(
        input_path,
        processed_path,
        metadata_path
    )

    # Step 4: Waveform visualization
    print("\n[4/4] Generating waveform...")

    generate_waveform(
        input_path,
        processed_path,
        waveform_path
    )

    # Final summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("Original audio :", input_path)
    print("Processed audio:", processed_path)
    print("Metadata report:", metadata_path)
    print("Waveform image :", waveform_path)

    print("\nAudio is ready for watermarking.")

    return {
        "original": str(input_path),
        "processed": str(processed_path),
        "metadata": str(metadata_path),
        "waveform": str(waveform_path),
        "status": "success"
    }


def main():

    parser = argparse.ArgumentParser(
        description="AURIS Audio Preprocessing Pipeline"
    )

    source = parser.add_mutually_exclusive_group(
        required=True
    )

    source.add_argument(
        "input",
        nargs="?",
        help="Path to existing audio file"
    )

    source.add_argument(
        "--record",
        action="store_true",
        help="Record speech using microphone"
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=10,
        help="Recording duration in seconds"
    )

    args = parser.parse_args()

    try:

        if args.record:

            from src.audio.recorder import record_audio

            timestamp = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            input_path = Path(
                "data/original"
            ) / f"recording_{timestamp}.wav"

            record_audio(
                input_path,
                duration=args.duration
            )

        else:

            input_path = args.input

        run_pipeline(input_path)

        return 0

    except Exception as error:

        print("\nPIPELINE FAILED")
        print("Reason:", error)

        return 1


if __name__ == "__main__":
    sys.exit(main())
