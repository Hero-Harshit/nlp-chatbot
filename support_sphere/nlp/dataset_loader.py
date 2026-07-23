"""Dataset loading, validation, and checksum verification."""

import hashlib
import json
from pathlib import Path
from typing import Any


class DatasetValidationError(Exception):
    """Raised when the intents dataset fails validation checks."""



def compute_file_hash(file_path: Path | str) -> str:
    """Compute SHA-256 checksum of a file to detect changes/staleness."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found at {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_data_hash(data: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 checksum from dictionary content."""
    serialized = json.dumps(data, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def validate_dataset(data: Any) -> list[dict[str, Any]]:
    """Validate intents dataset schema and content.

    Args:
        data: Parsed JSON data structure.

    Returns:
        List of validated intent dictionaries.

    Raises:
        DatasetValidationError: If validation fails.
    """
    if not isinstance(data, dict):
        raise DatasetValidationError("Root dataset must be a JSON object.")

    if "intents" not in data:
        raise DatasetValidationError("Dataset is missing required 'intents' key.")

    intents = data["intents"]
    if not isinstance(intents, list) or len(intents) == 0:
        raise DatasetValidationError(
            "'intents' must be a non-empty list of intent definitions."
        )

    seen_tags = set()

    for idx, item in enumerate(intents):
        if not isinstance(item, dict):
            raise DatasetValidationError(
                f"Intent at index {idx} must be a dictionary."
            )

        tag = item.get("tag")
        if not tag or not isinstance(tag, str) or not tag.strip():
            raise DatasetValidationError(
                f"Intent at index {idx} is missing a valid non-empty 'tag'."
            )
        tag = tag.strip()

        if tag in seen_tags:
            raise DatasetValidationError(
                f"Duplicate intent tag detected: '{tag}' at index {idx}."
            )
        seen_tags.add(tag)

        patterns = item.get("patterns")
        if not isinstance(patterns, list) or len(patterns) < 3:
            raise DatasetValidationError(
                f"Intent '{tag}' must have a list of at least 3 training patterns."
            )

        for p_idx, pat in enumerate(patterns):
            if not isinstance(pat, str) or not pat.strip():
                raise DatasetValidationError(
                    f"Intent '{tag}' contains an empty or non-string pattern at index {p_idx}."
                )

        responses = item.get("responses")
        if not isinstance(responses, list) or len(responses) < 1:
            raise DatasetValidationError(
                f"Intent '{tag}' must have at least one response in 'responses' list."
            )

        for r_idx, resp in enumerate(responses):
            if not isinstance(resp, str) or not resp.strip():
                raise DatasetValidationError(
                    f"Intent '{tag}' contains an empty response at index {r_idx}."
                )

    return intents


def load_intents_dataset(file_path: Path | str) -> tuple[list[dict[str, Any]], str]:
    """Load, validate, and compute hash for an intents JSON file.

    Args:
        file_path: Path to the JSON dataset file.

    Returns:
        Tuple of (validated_intents_list, sha256_hash).

    Raises:
        DatasetValidationError: On JSON decoding error or validation failure.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Intents dataset file not found: {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except json.JSONDecodeError as err:
        raise DatasetValidationError(
            f"Invalid JSON format in intents file {path}: {err}"
        ) from err
    except Exception as err:
        raise DatasetValidationError(
            f"Unable to read intents file {path}: {err}"
        ) from err

    validated_intents = validate_dataset(raw_data)
    file_hash = compute_file_hash(path)

    return validated_intents, file_hash
