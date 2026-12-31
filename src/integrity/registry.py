import hashlib
import hmac
import json
import os

from pathlib import Path


def get_secret_key():
    key = os.environ.get("AURIS_INTEGRITY_KEY")

    if not key:
        raise RuntimeError(
            "AURIS_INTEGRITY_KEY is not configured"
        )

    return key.encode("utf-8")


def sign_metadata(fingerprint):
    content = json.dumps(
        fingerprint,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    return hmac.new(
        get_secret_key(),
        content,
        hashlib.sha256
    ).hexdigest()


def save_fingerprint(fingerprint, output_path):
    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    record = {
        "fingerprint": fingerprint,
        "signature": sign_metadata(fingerprint)
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            record,
            file,
            indent=4
        )

    return str(path)


def load_fingerprint(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        record = json.load(file)

    expected_signature = sign_metadata(
        record["fingerprint"]
    )

    if not hmac.compare_digest(
        record["signature"],
        expected_signature
    ):
        raise ValueError(
            "Fingerprint metadata integrity check failed"
        )

    return record["fingerprint"]