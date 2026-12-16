
from pathlib import Path
from src.audio.validator import validate_audio

audio_folder = Path("data/original")
audio_files = sorted(audio_folder.glob("sample_*.wav"))

passed = 0
failed = 0

print("=" * 50)
print("AURIS - AUDIO VALIDATION TEST")
print("=" * 50)

for file in audio_files:

    print(f"\nTesting: {file.name}")

    try:
        result = validate_audio(file)

        print("Status      : VALID")
        print("Sample Rate :", result["sample_rate"], "Hz")
        print("Channels    :", result["channels"])
        print("Duration    :", result["duration"], "seconds")
        print("File Size   :", result["file_size_bytes"], "bytes")

        passed += 1

    except Exception as error:

        print("Status      : INVALID")
        print("Reason      :", error)

        failed += 1

print("\n" + "=" * 50)
print("VALIDATION SUMMARY")
print("=" * 50)

print("Total Files :", len(audio_files))
print("Passed      :", passed)
print("Failed      :", failed)

if audio_files and failed == 0:
    print("\nALL AUDIO FILES VALIDATED SUCCESSFULLY")
else:
    print("\nAUDIO VALIDATION REQUIRES ATTENTION")

