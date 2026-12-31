import argparse
import json

from pathlib import Path

from src.integrity.fingerprint import generate_fingerprint
from src.integrity.registry import save_fingerprint
from src.integrity.verifier import verify_audio_integrity


def main():
    parser = argparse.ArgumentParser(
        description="AURIS Audio Integrity Pipeline"
    )

    parser.add_argument("reference_audio")

    parser.add_argument(
        "candidate_audio",
        nargs="+"
    )

    args = parser.parse_args()

    reference = Path(args.reference_audio)

    fingerprint_path = (
        Path("outputs/fingerprints")
        / f"{reference.stem}.json"
    )

    report_directory = Path(
        "outputs/integrity_reports"
    )

    report_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("AURIS - AUDIO INTEGRITY VERIFICATION")
    print("=" * 60)

    print("\nStep 1: Preparing reference fingerprint")

    if not fingerprint_path.exists():
        fingerprint = generate_fingerprint(reference)

        save_fingerprint(
            fingerprint,
            fingerprint_path
        )

    print("Reference:", fingerprint_path)

    results = []

    for candidate in args.candidate_audio:
        print("\nVerifying:", candidate)

        result = verify_audio_integrity(
            fingerprint_path,
            candidate
        )

        results.append(result)

        print("Status:", result["status"])
        print("Hash match:", result["hash_match"])

        print(
            "Global similarity:",
            round(result["global_similarity"], 4)
        )

        print(
            "Segment similarity:",
            round(result["segment_similarity"], 4)
        )

        print(
            "Suspicious segments:",
            result["suspicious_segment_count"]
        )

    report_path = (
        report_directory / "integrity_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nReport saved:", report_path)
    print("Integrity verification completed")


if __name__ == "__main__":
    main()