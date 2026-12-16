
from pathlib import Path
from src.audio.preprocessor import preprocess_audio

INPUT_FOLDER = Path("data/original")
OUTPUT_FOLDER = Path("data/preprocessed")

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

audio_files = sorted(
    INPUT_FOLDER.glob("sample_*.wav")
)

passed = 0
failed = 0

print("=" * 50)
print("AURIS - BATCH AUDIO PREPROCESSING")
print("=" * 50)

for audio_file in audio_files:

    print("\nProcessing:", audio_file.name)

    output_file = OUTPUT_FOLDER / (
        audio_file.stem + "_processed.wav"
    )

    try:
        preprocess_audio(
            audio_file,
            output_file
        )

        passed += 1

    except Exception as error:
        print("Processing failed:", error)
        failed += 1

print("\n" + "=" * 50)
print("PREPROCESSING SUMMARY")
print("=" * 50)

print("Total Files :", len(audio_files))
print("Successful  :", passed)
print("Failed      :", failed)

if passed == 5 and failed == 0:
    print("\nALL FIVE AUDIO FILES PROCESSED SUCCESSFULLY")
else:
    print("\nPREPROCESSING REQUIRES ATTENTION")
