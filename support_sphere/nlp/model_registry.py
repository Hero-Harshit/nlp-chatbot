"""Model persistence, metadata management, and staleness detection."""

import datetime
import json
import logging
from pathlib import Path
from typing import Any

import joblib

from support_sphere.nlp.classifier import IntentClassifier
from support_sphere.nlp.dataset_loader import (
    compute_file_hash,
    load_intents_dataset,
)

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Manages saving, loading, and verifying intent classification models."""

    @staticmethod
    def save_model(
        classifier: IntentClassifier,
        model_path: Path | str,
        metadata_path: Path | str,
        dataset_hash: str,
        num_samples: int,
    ) -> dict[str, Any]:
        """Save classifier artifact and associated metadata.

        Args:
            classifier: Trained IntentClassifier instance.
            model_path: Destination path for .joblib model file.
            metadata_path: Destination path for metadata JSON file.
            dataset_hash: SHA-256 hash of the training dataset used.
            num_samples: Total training patterns count.

        Returns:
            Dictionary of saved metadata.
        """
        model_p = Path(model_path)
        meta_p = Path(metadata_path)

        model_p.parent.mkdir(parents=True, exist_ok=True)
        meta_p.parent.mkdir(parents=True, exist_ok=True)

        # Persist model pipeline and configuration
        save_payload = {
            "pipeline": classifier.pipeline,
            "classes": classifier.classes_,
            "confidence_threshold": classifier.confidence_threshold,
            "c_param": classifier.c_param,
            "ngram_range": classifier.ngram_range,
        }
        joblib.dump(save_payload, model_p)

        metadata = {
            "dataset_hash": dataset_hash,
            "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "num_samples": num_samples,
            "num_classes": len(classifier.classes_),
            "classes": classifier.classes_,
            "confidence_threshold": classifier.confidence_threshold,
            "c_param": classifier.c_param,
            "ngram_range": list(classifier.ngram_range),
            "library_version": "scikit-learn",
        }

        with open(meta_p, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info("Saved trained model to %s with metadata in %s", model_p, meta_p)
        return metadata

    @staticmethod
    def load_metadata(metadata_path: Path | str) -> dict[str, Any] | None:
        """Load metadata file if it exists."""
        meta_p = Path(metadata_path)
        if not meta_p.is_file():
            return None
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as err:
            logger.warning("Failed to load model metadata from %s: %s", meta_p, err)
            return None

    @classmethod
    def is_model_stale(
        cls,
        dataset_path: Path | str,
        metadata_path: Path | str,
    ) -> bool:
        """Check whether the persisted model is out of date with current dataset."""
        meta = cls.load_metadata(metadata_path)
        if not meta or "dataset_hash" not in meta:
            return True

        try:
            current_hash = compute_file_hash(dataset_path)
            return current_hash != meta["dataset_hash"]
        except (OSError, FileNotFoundError):
            return True

    @classmethod
    def load_model(
        cls,
        model_path: Path | str,
        metadata_path: Path | str,
        confidence_threshold: float | None = None,
    ) -> IntentClassifier:
        """Load persisted classifier from disk."""
        model_p = Path(model_path)
        if not model_p.is_file():
            raise FileNotFoundError(f"Model artifact not found at {model_p}")

        payload = joblib.load(model_p)
        threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else payload.get("confidence_threshold", IntentClassifier.DEFAULT_THRESHOLD)
        )

        classifier = IntentClassifier(
            confidence_threshold=threshold,
            ngram_range=tuple(payload.get("ngram_range", (1, 2))),
            c_param=payload.get("c_param", 8.0),
        )
        classifier.pipeline = payload["pipeline"]
        classifier.classes_ = payload["classes"]
        classifier.is_trained = True

        logger.info("Successfully loaded intent classifier from %s", model_p)
        return classifier

    @classmethod
    def train_from_dataset(
        cls,
        dataset_path: Path | str,
        model_path: Path | str,
        metadata_path: Path | str,
        confidence_threshold: float = IntentClassifier.DEFAULT_THRESHOLD,
    ) -> tuple[IntentClassifier, dict[str, Any]]:
        """Load dataset, train classifier, and save artifacts."""
        intents, dataset_hash = load_intents_dataset(dataset_path)

        texts: list[str] = []
        labels: list[str] = []

        for item in intents:
            tag = item["tag"]
            for pattern in item["patterns"]:
                texts.append(pattern)
                labels.append(tag)

        classifier = IntentClassifier(confidence_threshold=confidence_threshold)
        classifier.train(texts, labels)

        metadata = cls.save_model(
            classifier=classifier,
            model_path=model_path,
            metadata_path=metadata_path,
            dataset_hash=dataset_hash,
            num_samples=len(texts),
        )

        return classifier, metadata

    @classmethod
    def load_or_train(
        cls,
        dataset_path: Path | str,
        model_path: Path | str,
        metadata_path: Path | str,
        confidence_threshold: float = IntentClassifier.DEFAULT_THRESHOLD,
        force_retrain: bool = False,
    ) -> IntentClassifier:
        """Load model if valid and up-to-date; otherwise train and persist."""
        model_p = Path(model_path)

        if not force_retrain and model_p.is_file():
            if not cls.is_model_stale(dataset_path, metadata_path):
                try:
                    return cls.load_model(
                        model_path=model_p,
                        metadata_path=metadata_path,
                        confidence_threshold=confidence_threshold,
                    )
                except (OSError, KeyError, ValueError) as err:
                    logger.warning("Error loading existing model (%s). Retraining...", err)
            else:
                logger.info("Model artifact is stale compared to dataset. Retraining...")

        logger.info("Training new intent classification model...")
        classifier, _ = cls.train_from_dataset(
            dataset_path=dataset_path,
            model_path=model_path,
            metadata_path=metadata_path,
            confidence_threshold=confidence_threshold,
        )
        return classifier
