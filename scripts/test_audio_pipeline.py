
import os

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import soundfile as sf
from pathlib import Path
from audioseal import AudioSeal
from encodec import EncodecModel
from encodec.utils import convert_audio

ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data/original/test_tone.wav"

watermarked_path = (
    ROOT / "data/watermarked/pipeline_watermarked.wav"
)

reconstructed_path = (
    ROOT / "data/reconstructed/pipeline_reconstructed.wav"
)

watermarked_path.parent.mkdir(parents=True, exist_ok=True)
reconstructed_path.parent.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("AURIS - COMBINED AI PIPELINE")
print("=" * 55)

# 1. Load original audio

print("\n[1] Loading original audio...")

audio, sr = sf.read(
    input_path,
    dtype="float32",
    always_2d=True
)

original = torch.from_numpy(
    audio.mean(axis=1)
).unsqueeze(0).unsqueeze(0)

print("Original audio loaded")

# 2. Load AudioSeal models

print("\n[2] Loading AudioSeal models...")

generator = AudioSeal.load_generator(
    "audioseal_wm_16bits"
).eval()

detector = AudioSeal.load_detector(
    "audioseal_detector_16bits"
).eval()

print("AudioSeal models loaded")

# 3. Embed watermark

print("\n[3] Embedding watermark...")

with torch.no_grad():

    watermark = generator.get_watermark(
        original,
        sample_rate=sr
    )

    watermarked = original + watermark

sf.write(
    watermarked_path,
    watermarked.squeeze().cpu().numpy(),
    sr,
    subtype="FLOAT"
)

print("Watermarked audio saved")

# 4. Load EnCodec

print("\n[4] Loading EnCodec model...")

codec = EncodecModel.encodec_model_24khz()
codec.eval()
codec.set_target_bandwidth(6.0)

print("EnCodec loaded")

# 5. Prepare watermarked audio

codec_input = convert_audio(
    watermarked.squeeze(0),
    sr,
    codec.sample_rate,
    codec.channels
).unsqueeze(0)

# 6. Compress and reconstruct

print("\n[5] Compressing watermarked audio...")

with torch.no_grad():

    encoded = codec.encode(codec_input)

    reconstructed = codec.decode(encoded)

reconstructed = reconstructed[
    ..., :codec_input.shape[-1]
]

print("Audio reconstruction completed")

sf.write(
    reconstructed_path,
    reconstructed.squeeze().cpu().numpy(),
    codec.sample_rate,
    subtype="FLOAT"
)

print("Reconstructed audio saved")

# 7. Reload reconstructed audio

saved_audio, saved_sr = sf.read(
    reconstructed_path,
    dtype="float32",
    always_2d=True
)

saved_waveform = torch.from_numpy(
    saved_audio.T.copy()
)

reconstructed_16k = convert_audio(
    saved_waveform,
    saved_sr,
    sr,
    1
).unsqueeze(0)

# 8. Compare watermark detection

print("\n[6] Checking watermark survival...")

with torch.no_grad():

    original_score, _ = detector.detect_watermark(
        original,
        sample_rate=sr
    )

    watermarked_score, _ = detector.detect_watermark(
        watermarked,
        sample_rate=sr
    )

    reconstructed_score, _ = detector.detect_watermark(
        reconstructed_16k,
        sample_rate=sr
    )

original_score = float(original_score)
watermarked_score = float(watermarked_score)
reconstructed_score = float(reconstructed_score)

# 9. Display final results

print("\n" + "=" * 55)
print("AURIS - PIPELINE RESULTS")
print("=" * 55)

print(f"Original detection:      {original_score * 100:.2f}%")

print(f"Watermarked detection:   {watermarked_score * 100:.2f}%")

print(f"Reconstructed detection: {reconstructed_score * 100:.2f}%")

if watermarked_score < 0.5:

    print("\nRESULT: INITIAL WATERMARK TEST FAILED")

elif reconstructed_score >= 0.5:

    print("\nRESULT: WATERMARK SURVIVED COMPRESSION")

else:

    print("\nRESULT: WATERMARK NOT DETECTED AFTER COMPRESSION")

print("\nCombined pipeline execution completed.")

print("=" * 55)
