import os

os.environ["TORCH_COMPILE_DISABLE"] = "1"

import json
import argparse
from pathlib import Path

from src.watermark.message import (
    generate_message,
    message_to_string
)

from src.watermark.embedder import embed_watermark
from src.watermark.extractor import verify_message
from src.watermark.evaluator import evaluate_quality


def run_pipeline(input_path):

    if not Path(input_path).is_file():
        raise FileNotFoundError(input_path)

    name = Path(input_path).stem

    output_path = (
        f"data/watermarked/{name}_watermarked.wav"
    )

    print("Step 1: Generating watermark...")

    message = generate_message()

    print("Watermark:", message_to_string(message))

    print("Step 2: Embedding watermark...")

    embed_watermark(
        input_path,
        output_path,
        message
    )

    print("Step 3: Verifying watermark...")

    verification = verify_message(
        output_path,
        message.flatten().tolist()
    )

    print("Step 4: Evaluating audio quality...")

    quality = evaluate_quality(
        input_path,
        output_path
    )

    report = {
        "original_audio": str(input_path),
        "watermarked_audio": output_path,
        "watermark": message_to_string(message),
        "verification": verification,
        "quality": quality
    }

    metadata_dir = Path("data/watermark_metadata")

    metadata_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata_path = metadata_dir / f"{name}.json"

    metadata_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nFinal Report:")
    print(json.dumps(report, indent=4))

    print("\nMetadata saved:", metadata_path)

    if verification["message_verified"]:
        print("Watermark verification successful")
    else:
        print("WARNING: Watermark verification failed")

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("input_path")

    args = parser.parse_args()

    run_pipeline(args.input_path)