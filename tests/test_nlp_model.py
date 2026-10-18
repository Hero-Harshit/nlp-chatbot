"""Tests for NLP text preprocessing, classifier, confidence handling, and model registry."""

import json
from pathlib import Path

import pytest

from support_sphere.nlp.classifier import IntentClassifier, PredictionResult
from support_sphere.nlp.model_registry import ModelRegistry
from support_sphere.nlp.preprocessor import clean_text, expand_contractions


def test_expand_contractions():
    """Verify standard contraction expansions."""
    assert expand_contractions("I'm happy") == "i am happy"
    assert expand_contractions("what's that") == "what is that"
    assert expand_contractions("can't do it") == "cannot do it"
    assert expand_contractions("don't know") == "do not know"


def test_clean_text_normalization():
    """Verify punctuation removal, lowercasing, and whitespace normalization."""
    assert clean_text("  HELLO, WORLD!  ") == "hello world"
    assert clean_text("What's up???") == "what is up"
    assert clean_text("Multiple    spaces---here") == "multiple spaces here"
    assert clean_text("") == ""
    assert clean_text(None) == ""


def test_untrained_classifier_prediction():
    """Predicting on an untrained classifier should safely return fallback."""
    clf = IntentClassifier()
    result = clf.predict("hello")
    assert result.intent == IntentClassifier.FALLBACK_INTENT
    assert result.confidence == 0.0
    assert result.is_confident is False


def test_classifier_invalid_training_inputs():
    """Classifier should reject mismatched texts/labels or insufficient classes."""
    clf = IntentClassifier()

    with pytest.raises(ValueError, match="Mismatch"):
        clf.train(["text1", "text2"], ["label1"])

    with pytest.raises(ValueError, match="at least 2 distinct"):
        clf.train(["hi", "hello"], ["greeting", "greeting"])


def test_classifier_training_and_confidence():
    """Train small classifier and verify prediction structure and confidence scoring."""
    clf = IntentClassifier(confidence_threshold=0.5)
    texts = [
        "hello there",
        "hi",
        "good morning",
        "where is my order",
        "track my package",
        "order status",
    ]
    labels = [
        "greeting",
        "greeting",
        "greeting",
        "order_tracking",
        "order_tracking",
        "order_tracking",
    ]

    clf.train(texts, labels)
    assert clf.is_trained is True

    # Test in-scope greeting
    res_greet = clf.predict("Hello!")
    assert res_greet.intent == "greeting"
    assert res_greet.confidence >= 0.5
    assert res_greet.is_confident is True

    # Test in-scope tracking
    res_track = clf.predict("Track my package please")
    assert res_track.intent == "order_tracking"
    assert res_track.confidence >= 0.5
    assert res_track.is_confident is True

    # Test empty string returns fallback with 0 confidence
    res_empty = clf.predict("   ")
    assert res_empty.intent == IntentClassifier.FALLBACK_INTENT
    assert res_empty.confidence == 0.0
    assert res_empty.is_confident is False


def test_classifier_to_dict_serialization():
    """Verify PredictionResult to_dict formatting."""
    pred = PredictionResult(
        intent="greeting",
        confidence=0.87654,
        is_confident=True,
        cleaned_text="hello",
        all_scores={"greeting": 0.87654, "goodbye": 0.12345},
    )
    d = pred.to_dict()
    assert d["intent"] == "greeting"
    assert d["confidence"] == 0.8765
    assert d["is_confident"] is True
    assert d["all_scores"]["greeting"] == 0.8765


def test_model_registry_save_load_and_staleness(tmp_path: Path):
    """Test full cycle: save model, load model, detect stale model upon dataset change."""
    dataset_file = tmp_path / "intents.json"
    model_file = tmp_path / "model.joblib"
    meta_file = tmp_path / "metadata.json"

    dataset_content = {
        "intents": [
            {
                "tag": "greeting",
                "patterns": ["hello", "hi there", "hey", "greetings"],
                "responses": ["Hello!"],
            },
            {
                "tag": "goodbye",
                "patterns": ["bye", "see you later", "farewell", "take care"],
                "responses": ["Goodbye!"],
            },
        ]
    }
    dataset_file.write_text(json.dumps(dataset_content), encoding="utf-8")

    # Train and save
    _clf, meta = ModelRegistry.train_from_dataset(
        dataset_path=dataset_file,
        model_path=model_file,
        metadata_path=meta_file,
        confidence_threshold=0.5,
    )
    assert model_file.exists()
    assert meta_file.exists()
    assert meta["num_samples"] == 8
    assert meta["num_classes"] == 2

    # Model is fresh right now
    assert ModelRegistry.is_model_stale(dataset_file, meta_file) is False

    # Load model from disk
    loaded_clf = ModelRegistry.load_model(model_file, meta_file)
    assert loaded_clf.is_trained is True
    pred = loaded_clf.predict("hello")
    assert pred.intent == "greeting"

    # Modify dataset file -> model should now be marked stale
    dataset_content["intents"][0]["patterns"].append("yo there")
    dataset_file.write_text(json.dumps(dataset_content), encoding="utf-8")

    assert ModelRegistry.is_model_stale(dataset_file, meta_file) is True


def test_model_registry_load_or_train_missing_file(tmp_path: Path):
    """load_or_train should train from scratch if model file does not exist."""
    dataset_file = tmp_path / "intents.json"
    model_file = tmp_path / "nonexistent.joblib"
    meta_file = tmp_path / "nonexistent_meta.json"

    dataset_content = {
        "intents": [
            {
                "tag": "greeting",
                "patterns": ["hello", "hi", "hey"],
                "responses": ["Hello!"],
            },
            {
                "tag": "goodbye",
                "patterns": ["bye", "farewell", "later"],
                "responses": ["Bye!"],
            },
        ]
    }
    dataset_file.write_text(json.dumps(dataset_content), encoding="utf-8")

    clf = ModelRegistry.load_or_train(
        dataset_path=dataset_file,
        model_path=model_file,
        metadata_path=meta_file,
    )
    assert clf.is_trained is True
    assert model_file.exists()
