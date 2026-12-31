
from src.watermark.detector import detect_watermark


def calculate_ber(expected, extracted):

    if len(expected) != len(extracted):
        raise ValueError("Message lengths must match")

    if not expected:
        raise ValueError("Message cannot be empty")

    errors = sum(
        a != b for a, b in zip(expected, extracted)
    )

    return errors / len(expected)


def evaluate_tampering(results, expected_message):

    if (
        len(expected_message) != 16
        or any(bit not in (0, 1) for bit in expected_message)
    ):
        raise ValueError("Expected a 16-bit binary message")

    evaluations = []

    for item in results:

        detection = detect_watermark(item["file"])

        detected = bool(detection["detected"])

        raw_message = detection.get("message")

        extracted = (
            [int(bit) for bit in raw_message]
            if raw_message is not None
            else []
        )

        if detected and len(extracted) == len(expected_message):

            errors = sum(
                a != b
                for a, b in zip(
                    expected_message, extracted
                )
            )

            ber = calculate_ber(
                expected_message, extracted
            )

        else:
            errors = None
            ber = None

        evaluation = {
            **item,
            "watermark_detected": detected,
            "detection_probability": float(
                detection["probability"]
            ),
            "expected_message": expected_message,
            "extracted_message": extracted,
            "bit_errors": errors,
            "bit_error_rate": ber,
            "message_verified": (
                detected and ber == 0.0
            )
        }

        evaluations.append(evaluation)

        print(
            f"{item['attack']}: "
            f"Detected={detected}, "
            f"Probability={detection['probability']:.4f}, "
            f"BER={ber}"
        )

    return evaluations
