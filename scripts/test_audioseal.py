import os

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import soundfile as sf
from pathlib import Path
from audioseal import AudioSeal

print("=" * 50)
print("AURIS - AUDIOSEAL MODEL TEST")
print("=" * 50)

# Step 1: Define file paths
ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data/original/test_tone.wav"
output_path = ROOT / "data/watermarked/test_watermarked.wav"

output_path.parent.mkdir(parents=True, exist_ok=True)

# Step 2: Load original audio
print("\n[1] Loading original audio...")

audio, sample_rate = sf.read(
    input_path,
    dtype="float32"
)

if audio.ndim > 1:
    audio = audio.mean(axis=1)

waveform = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)

print("Sample rate:", sample_rate)
print("Audio shape:", waveform.shape)
print("Duration:", waveform.shape[-1] / sample_rate, "seconds")

# Step 3: Load pretrained models
print("\n[2] Loading AudioSeal generator...")

generator = AudioSeal.load_generator(
    "audioseal_wm_16bits"
).eval()

print("Generator loaded successfully")

print("\n[3] Loading AudioSeal detector...")

detector = AudioSeal.load_detector(
    "audioseal_detector_16bits"
).eval()

print("Detector loaded successfully")

# Step 4: Generate watermark
print("\n[4] Generating invisible watermark...")

with torch.no_grad():
    watermark = generator.get_watermark(
        waveform,
        sample_rate=sample_rate
    )

    watermarked_audio = waveform + watermark

print("Watermark generated successfully")

# Step 5: Save watermarked audio
print("\n[5] Saving watermarked audio...")

sf.write(
    output_path,
    watermarked_audio.squeeze().cpu().numpy(),
    sample_rate,
    subtype="FLOAT"
)

print("Saved to:", output_path)

# Step 6: Reload the saved file
saved_audio, saved_sr = sf.read(
    output_path,
    dtype="float32"
)

saved_waveform = torch.from_numpy(
    saved_audio
).unsqueeze(0).unsqueeze(0)

# Step 7: Detect watermark
print("\n[6] Testing watermark detection...")

with torch.no_grad():
    original_score, _ = detector.detect_watermark(
        waveform,
        sample_rate=sample_rate
    )

    watermarked_score, message = detector.detect_watermark(
        saved_waveform,
        sample_rate=saved_sr
    )

original_score = float(original_score)
watermarked_score = float(watermarked_score)

# Step 8: Display results
print("\n" + "=" * 50)
print("AURIS - TEST RESULTS")
print("=" * 50)

print(f"Original audio score: {original_score:.4f}")
print(f"Watermarked audio score: {watermarked_score:.4f}")

print(f"Original detection: {original_score * 100:.2f}%")
print(f"Watermarked detection: {watermarked_score * 100:.2f}%")

print("Decoded message:", message)

if watermarked_score >= 0.5:
    print("RESULT: WATERMARK DETECTED")
else:
    print("RESULT: WATERMARK NOT DETECTED")

print("\nAudioSeal execution test completed.")
print("=" * 50)
