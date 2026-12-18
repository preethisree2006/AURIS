from src.watermark.detector import detect_watermark


def verify_message(audio_path, expected_message):

    result = detect_watermark(audio_path)

    extracted = result["message"]

    if len(extracted) != len(expected_message):
        raise ValueError("Message length mismatch")

    errors = sum(
        a != b
        for a, b in zip(extracted, expected_message)
    )

    ber = errors / len(expected_message)

    return {
        "watermark_detected": result["detected"],
        "expected_message": expected_message,
        "extracted_message": extracted,
        "bit_errors": errors,
        "bit_error_rate": ber,
        "message_verified": (
            result["detected"] and errors == 0
        )
    }