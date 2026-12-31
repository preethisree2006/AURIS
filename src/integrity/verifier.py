from src.integrity.fingerprint import generate_fingerprint
from src.integrity.comparator import compare_fingerprints
from src.integrity.registry import load_fingerprint


def verify_audio_integrity(
    reference_path,
    candidate_path,
    similarity_threshold=0.95,
    segment_threshold=0.90,
    duration_tolerance=0.25
):
    reference = load_fingerprint(reference_path)

    candidate = generate_fingerprint(
        candidate_path,
        reference["segment_seconds"]
    )

    hash_match = (
        reference["sha256"] == candidate["sha256"]
    )

    comparison = compare_fingerprints(
        reference,
        candidate,
        segment_threshold
    )

    suspicious_segments = [
        segment
        for segment in comparison["segments"]
        if segment["status"] != "similar"
    ]

    global_score = comparison["global_similarity"]
    duration_difference = comparison["duration_difference"]

    if hash_match:
        status = "EXACT_MATCH"

    elif global_score < 0.70:
        status = "LOW_SIMILARITY"

    elif (
        global_score >= similarity_threshold
        and not suspicious_segments
        and duration_difference <= duration_tolerance
    ):
        status = "SIMILAR_AUDIO"

    else:
        status = "POTENTIALLY_MODIFIED"

    return {
        "reference_file": reference["filename"],
        "candidate_file": candidate["filename"],
        "metadata_verified": True,
        "hash_match": hash_match,
        "status": status,
        "global_similarity": global_score,
        "segment_similarity": comparison[
            "segment_similarity"
        ],
        "duration_difference": duration_difference,
        "suspicious_segment_count": len(
            suspicious_segments
        ),
        "suspicious_segments": suspicious_segments,
        "all_segments": comparison["segments"]
    }