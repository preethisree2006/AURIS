import hashlib
from pathlib import Path


def calculate_sha256(file_path):
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(file_path)

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(65536), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_hash(file_path, expected_hash):
    actual_hash = calculate_sha256(file_path)
    return actual_hash == expected_hash