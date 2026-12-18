
import argparse
import json
from pathlib import Path

from src.codec.encoder import encode_audio
from src.codec.decoder import decode_audio
from src.codec.evaluator import evaluate_codec, calculate_ber
from src.watermark.detector import detect_watermark


def to_jsonable(value):
    if hasattr(value, "tolist"):
        return value.tolist()

    if isinstance(value, dict):
        return {
            key: to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]

    return value


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("input")
    parser.add_argument("--bandwidth", type=float, default=6.0)
    parser.add_argument("--message", default=None)

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    if args.message is not None:
        if len(args.message) != 16 or any(
            bit not in "01" for bit in args.message
        ):
            parser.error("--message must contain exactly 16 binary bits")

    name = input_path.stem

    tag = f"{name}_{args.bandwidth:g}kbps"

    encoded_path = Path("data/encoded") / f"{tag}.pt"

    reconstructed_path = (
        Path("data/reconstructed") / f"{tag}_reconstructed.wav"
    )

    report_path = Path("outputs/codec_reports") / f"{tag}.json"

    print("\n--- AURIS MODULE 4 ---")

    print("\n1. Encoding audio")
    encode_audio(input_path, encoded_path, args.bandwidth)

    print("\n2. Reconstructing audio")
    decode_audio(encoded_path, reconstructed_path)

    print("\n3. Evaluating audio quality")
    results = evaluate_codec(
        input_path,
        reconstructed_path,
        encoded_path
    )

    print("\n4. Verifying watermark")

    before = to_jsonable(
        detect_watermark(str(input_path))
    )

    after = to_jsonable(
        detect_watermark(str(reconstructed_path))
    )

    results["watermark_before"] = before
    results["watermark_after"] = after

    results["ber_against_embedded_message"] = None

    if args.message is not None:
        original_bits = [int(bit) for bit in args.message]

        if isinstance(after, dict) and "message" in after:
            results["ber_against_embedded_message"] = calculate_ber(
                original_bits,
                after["message"]
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(results, indent=4))

    print("\nReport saved:", report_path)
    print("\nMODULE 4 PIPELINE COMPLETED")


if __name__ == "__main__":
    main()
