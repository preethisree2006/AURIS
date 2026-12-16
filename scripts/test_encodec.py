
import os

os.environ["TORCHDYNAMO_DISABLE"] = "1"

import torch
import soundfile as sf
from pathlib import Path
from encodec import EncodecModel
from encodec.utils import convert_audio

print("=" * 50)
print("AURIS - ENCODEC MODEL TEST")
print("=" * 50)

# Step 1: Define file paths

ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data/original/test_tone.wav"

output_path = (
    ROOT / "data/reconstructed/test_reconstructed.wav"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

# Step 2: Load original audio

print("\n[1] Loading original audio...")

audio, sample_rate = sf.read(
    input_path,
    dtype="float32",
    always_2d=True
)

waveform = torch.from_numpy(audio.T.copy())

print("Original sample rate:", sample_rate)
print("Original audio shape:", waveform.shape)
print("Original duration:", waveform.shape[-1] / sample_rate)

# Step 3: Load pretrained EnCodec model

print("\n[2] Loading EnCodec pretrained model...")

model = EncodecModel.encodec_model_24khz()
model.eval()

model.set_target_bandwidth(6.0)

print("EnCodec model loaded successfully")
print("Model sample rate:", model.sample_rate)
print("Target bandwidth: 6 kbps")

# Step 4: Prepare audio for EnCodec

print("\n[3] Preparing audio...")

waveform = convert_audio(
    waveform,
    sample_rate,
    model.sample_rate,
    model.channels
)

waveform = waveform.unsqueeze(0)

print("Prepared audio shape:", waveform.shape)

# Step 5: Encode audio

print("\n[4] Compressing audio...")

with torch.no_grad():
    encoded_frames = model.encode(waveform)

codes = torch.cat(
    [frame[0] for frame in encoded_frames],
    dim=-1
)

print("Audio encoded successfully")
print("Encoded codes shape:", codes.shape)
print("Number of code values:", codes.numel())

# Step 6: Decode audio

print("\n[5] Reconstructing audio...")

with torch.no_grad():
    reconstructed = model.decode(encoded_frames)

reconstructed = reconstructed[..., :waveform.shape[-1]]

print("Audio reconstructed successfully")
print("Reconstructed shape:", reconstructed.shape)

# Step 7: Save reconstructed audio

print("\n[6] Saving reconstructed audio...")

output_audio = (
    reconstructed.squeeze(0)
    .transpose(0, 1)
    .cpu()
    .numpy()
)

sf.write(
    output_path,
    output_audio,
    model.sample_rate,
    subtype="PCM_16"
)

# Step 8: Display results

print("\n" + "=" * 50)
print("AURIS - ENCODEC TEST RESULTS")
print("=" * 50)

print("Original file:", input_path.name)
print("Reconstructed file:", output_path.name)

print("Original file size:", input_path.stat().st_size, "bytes")
print("Reconstructed WAV size:", output_path.stat().st_size, "bytes")

print("Codec target bandwidth: 6 kbps")
print("Output sample rate:", model.sample_rate)

print(
    "Reconstructed duration:",
    reconstructed.shape[-1] / model.sample_rate,
    "seconds"
)

print("Saved to:", output_path)

print("\nRESULT: ENCODEC TEST SUCCESSFUL")
print("=" * 50)
