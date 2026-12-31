import numpy as np


def cosine_similarity(vector_a, vector_b):
    a = np.asarray(vector_a, dtype=np.float64)
    b = np.asarray(vector_b, dtype=np.float64)

    if a.shape != b.shape:
        raise ValueError("Feature dimensions must match")

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 1.0 if np.array_equal(a, b) else 0.0

    similarity = np.dot(a, b) / denominator

    return float(np.clip(similarity, 0.0, 1.0))


def compare_fingerprints(
    reference,
    candidate,
    segment_threshold=0.90
):
    global_similarity = cosine_similarity(
        reference["global_features"],
        candidate["global_features"]
    )

    reference_segments = reference["segments"]
    candidate_segments = candidate["segments"]

    segment_results = []

    total_segments = max(
        len(reference_segments),
        len(candidate_segments)
    )

    for index in range(total_segments):
        if (
            index >= len(reference_segments)
            or index >= len(candidate_segments)
        ):
            segment_results.append({
                "segment": index + 1,
                "similarity": 0.0,
                "status": "missing_or_extra"
            })
            continue

        ref = reference_segments[index]
        test = candidate_segments[index]

        score = cosine_similarity(
            ref["features"],
            test["features"]
        )

        segment_results.append({
            "segment": index + 1,
            "start_seconds": test["start_seconds"],
            "end_seconds": test["end_seconds"],
            "similarity": score,
            "status": (
                "similar"
                if score >= segment_threshold
                else "suspicious"
            )
        })

    average_similarity = (
        float(np.mean([
            item["similarity"]
            for item in segment_results
        ]))
        if segment_results else 0.0
    )

    return {
        "global_similarity": global_similarity,
        "segment_similarity": average_similarity,
        "duration_difference": abs(
            reference["duration_seconds"]
            - candidate["duration_seconds"]
        ),
        "segments": segment_results
    }