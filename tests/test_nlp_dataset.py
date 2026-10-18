"""Tests for dataset loading, schema validation, and checksum calculation."""

from pathlib import Path

import pytest

from support_sphere.config import Config
from support_sphere.nlp.dataset_loader import (
    DatasetValidationError,
    compute_file_hash,
    load_intents_dataset,
    validate_dataset,
)


def test_load_valid_intents_dataset():
    """Verify that the production intents.json loads and validates successfully."""
    intents, file_hash = load_intents_dataset(Config.INTENTS_DATA_PATH)
    assert isinstance(intents, list)
    assert len(intents) >= 16
    assert isinstance(file_hash, str)
    assert len(file_hash) == 64  # SHA-256 hex length


def test_validate_dataset_missing_intents_key():
    """Dataset missing the 'intents' top-level key must raise DatasetValidationError."""
    with pytest.raises(DatasetValidationError, match="missing required 'intents'"):
        validate_dataset({"version": "1.0"})


def test_validate_dataset_non_dict_root():
    """Dataset with a non-dict root must raise DatasetValidationError."""
    with pytest.raises(DatasetValidationError, match="Root dataset must be a JSON object"):
        validate_dataset(["item1", "item2"])


def test_validate_dataset_empty_intents_list():
    """Empty intents list must raise DatasetValidationError."""
    with pytest.raises(DatasetValidationError, match="non-empty list"):
        validate_dataset({"intents": []})


def test_validate_dataset_duplicate_tag():
    """Duplicate tags within the dataset must be detected and rejected."""
    bad_data = {
        "intents": [
            {
                "tag": "greeting",
                "patterns": ["hi", "hello", "hey there"],
                "responses": ["Hi!"],
            },
            {
                "tag": "greeting",
                "patterns": ["good morning", "yo", "greetings"],
                "responses": ["Hello!"],
            },
        ]
    }
    with pytest.raises(DatasetValidationError, match="Duplicate intent tag detected: 'greeting'"):
        validate_dataset(bad_data)


def test_validate_dataset_missing_tag():
    """Intent without a tag must raise an error."""
    bad_data = {
        "intents": [
            {
                "patterns": ["hi", "hello", "hey there"],
                "responses": ["Hi!"],
            }
        ]
    }
    with pytest.raises(DatasetValidationError, match="missing a valid non-empty 'tag'"):
        validate_dataset(bad_data)


def test_validate_dataset_insufficient_patterns():
    """Intent with fewer than 3 patterns must fail validation."""
    bad_data = {
        "intents": [
            {
                "tag": "test_tag",
                "patterns": ["only one pattern"],
                "responses": ["response"],
            }
        ]
    }
    with pytest.raises(DatasetValidationError, match="at least 3 training patterns"):
        validate_dataset(bad_data)


def test_validate_dataset_empty_pattern_string():
    """Empty string patterns must be caught."""
    bad_data = {
        "intents": [
            {
                "tag": "test_tag",
                "patterns": ["pattern 1", "   ", "pattern 3"],
                "responses": ["response"],
            }
        ]
    }
    with pytest.raises(DatasetValidationError, match="empty or non-string pattern"):
        validate_dataset(bad_data)


def test_validate_dataset_missing_responses():
    """Intent without responses must fail validation."""
    bad_data = {
        "intents": [
            {
                "tag": "test_tag",
                "patterns": ["pattern 1", "pattern 2", "pattern 3"],
                "responses": [],
            }
        ]
    }
    with pytest.raises(DatasetValidationError, match="at least one response"):
        validate_dataset(bad_data)


def test_load_non_existent_file(tmp_path: Path):
    """Attempting to load a nonexistent file must raise FileNotFoundError."""
    missing_file = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_intents_dataset(missing_file)


def test_load_malformed_json_file(tmp_path: Path):
    """Corrupted JSON file must raise DatasetValidationError."""
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{ this is not valid json : 123", encoding="utf-8")

    with pytest.raises(DatasetValidationError, match="Invalid JSON format"):
        load_intents_dataset(corrupt_file)


def test_compute_file_hash(tmp_path: Path):
    """File hash must be consistent for identical content."""
    sample = tmp_path / "sample.txt"
    sample.write_text("Hello SupportSphere AI", encoding="utf-8")
    h1 = compute_file_hash(sample)
    h2 = compute_file_hash(sample)
    assert h1 == h2
    assert len(h1) == 64
