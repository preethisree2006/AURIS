
from pathlib import Path
from src.audio.visualizer import generate_waveform

ORIGINAL_FOLDER = Path("data/original")
PROCESSED_FOLDER = Path("data/preprocessed")
OUTPUT_FOLDER = Path("outputs/waveforms")

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

audio_files = sorted(
    ORIGINAL_FOLDER.glob("sample_*.wav")
)

passed = 0
failed = 0

print("=" * 50)
print("AURIS - BATCH WAVEFORM GENERATION")
print("=" * 50)

for original_file in audio_files:

    processed_file = PROCESSED_FOLDER / (
        original_file.stem + "_processed.wav"
    )

    output_file = OUTPUT_FOLDER / (
        original_file.stem + ".png"
    )

    print("\nProcessing:", original_file.name)

    try:

        generate_waveform(
            original_file,
            processed_file,
            output_file
        )

        passed += 1

    except Exception as error:

        print("Waveform generation failed:", error)

        failed += 1

print("\n" + "=" * 50)
print("WAVEFORM GENERATION SUMMARY")
print("=" * 50)

print("Total Files :", len(audio_files))
print("Successful  :", passed)
print("Failed      :", failed)

if passed == 5 and failed == 0:
    print("\nALL FIVE WAVEFORMS GENERATED SUCCESSFULLY")
else:
    print("\nWAVEFORM GENERATION REQUIRES ATTENTION")
