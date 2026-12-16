
from pathlib import Path
import sounddevice as sd
import soundfile as sf

from src.audio.validator import validate_audio


def list_microphones():

    devices = sd.query_devices()

    print("\nAVAILABLE MICROPHONES")
    print("=" * 40)

    for index, device in enumerate(devices):

        if device["max_input_channels"] > 0:

            print(
                f"{index}: {device['name']}"
            )


def record_audio(
    output_path,
    duration=10,
    device=None
):

    # Step 1: Validate recording duration
    if not 1 <= duration <= 60:
        raise ValueError(
            "Recording duration must be 1-60 seconds."
        )

    # Step 2: Detect microphone
    device_info = sd.query_devices(
        device,
        kind="input"
    )

    sample_rate = int(
        device_info["default_samplerate"]
    )

    # Step 3: Check microphone settings
    sd.check_input_settings(
        device=device,
        channels=1,
        dtype="float32",
        samplerate=sample_rate
    )

    # Step 4: Prepare output location
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output_path.exists():
        raise FileExistsError(
            "Recording already exists. Use a new filename."
        )

    # Step 5: Display recording information
    print("=" * 50)
    print("AURIS - LIVE MICROPHONE RECORDING")
    print("=" * 50)

    print("Microphone:", device_info["name"])
    print("Sample rate:", sample_rate)
    print("Duration:", duration, "seconds")

    print("\nRecording started. Speak now!")

    # Step 6: Record audio
    recording = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device
    )

    # Wait until recording finishes
    sd.wait()

    print("Recording completed.")

    # Step 7: Save original audio
    sf.write(
        output_path,
        recording,
        sample_rate,
        subtype="PCM_16"
    )

    # Step 8: Validate recorded audio
    metadata = validate_audio(output_path)

    print("\nAudio saved:", output_path)
    print("Validation:", metadata["status"])
    print("Duration:", metadata["duration"])

    return str(output_path)
