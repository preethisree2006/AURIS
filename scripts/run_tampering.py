
import argparse
import json
import csv
from pathlib import Path

from src.tamper.simulator import simulate_tampering
from src.tamper.evaluator import evaluate_tampering
from src.watermark.detector import detect_watermark


def main():

    parser = argparse.ArgumentParser(
        description="AURIS Module 5 - Tamper Simulation"
    )

    parser.add_argument("input_audio")
    parser.add_argument("--replacement", default=None)
    parser.add_argument("--message", required=True)

    args = parser.parse_args()

    if (
        len(args.message) != 16
        or any(bit not in "01" for bit in args.message)
    ):
        parser.error(
            "Message must contain exactly 16 binary bits"
        )

    expected_message = [
        int(bit) for bit in args.message
    ]

    print("\n===================================")
    print("AURIS - MODULE 5: TAMPER SIMULATION")
    print("===================================")

    # Step 1: Verify original watermark

    print("\nStep 1: Verifying original watermark")

    baseline = detect_watermark(args.input_audio)

    if not baseline["detected"]:
        raise RuntimeError(
            "Input watermark was not detected"
        )

    baseline_message = [
        int(bit) for bit in baseline["message"]
    ]

    if baseline_message != expected_message:
        raise RuntimeError(
            "Original watermark message mismatch"
        )

    print("Original watermark verified")
    print("Message:", args.message)
    print("Probability:", baseline["probability"])

    # Step 2: Generate tampered audio

    print("\nStep 2: Generating tampered audio")

    results = simulate_tampering(
        args.input_audio,
        replacement_path=args.replacement
    )

    # Step 3: Evaluate watermark robustness

    print("\nStep 3: Evaluating watermark robustness")

    evaluations = evaluate_tampering(
        results, expected_message
    )

    detected_count = sum(
        item["watermark_detected"]
        for item in evaluations
    )

    verified_count = sum(
        item["message_verified"]
        for item in evaluations
    )

    total = len(evaluations)

    report = {
        "input_audio": args.input_audio,
        "expected_message": expected_message,
        "baseline_probability": float(
            baseline["probability"]
        ),
        "total_attacks": total,
        "watermark_detected_count": detected_count,
        "message_verified_count": verified_count,
        "detection_success_rate": detected_count / total,
        "message_verification_rate": verified_count / total,
        "results": evaluations
    }

    # Step 4: Generate reports

    print("\nStep 4: Saving evaluation reports")

    report_dir = Path("outputs/tamper_reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    name = Path(args.input_audio).stem

    json_path = report_dir / (
        name + "_tamper_report.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    csv_path = report_dir / (
        name + "_tamper_comparison.csv"
    )

    fields = [
        "attack",
        "watermark_detected",
        "detection_probability",
        "bit_errors",
        "bit_error_rate",
        "message_verified",
        "original_duration",
        "modified_duration"
    ]

    with open(
        csv_path, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()

        for item in evaluations:

            writer.writerow({
                field: item[field]
                for field in fields
            })

    # Step 5: Display summary

    print("\n========== FINAL SUMMARY ==========")

    print("Total attacks:", total)

    print(
        "Watermark detected:",
        f"{detected_count}/{total}"
    )

    print(
        "Message verified:",
        f"{verified_count}/{total}"
    )

    print(
        "Detection success rate:",
        f"{detected_count / total * 100:.2f}%"
    )

    print(
        "Message verification rate:",
        f"{verified_count / total * 100:.2f}%"
    )

    print("JSON report:", json_path)
    print("CSV report:", csv_path)

    print("\nModule 5 completed successfully!")


if __name__ == "__main__":
    main()
