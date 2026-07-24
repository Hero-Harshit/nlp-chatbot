"""NLP Intent Classifier using TF-IDF and Logistic Regression."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from support_sphere.nlp.preprocessor import clean_text


@dataclass
class PredictionResult:
    """Structured result of intent prediction."""

    intent: str
    confidence: float
    is_confident: bool
    cleaned_text: str
    all_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "is_confident": self.is_confident,
            "cleaned_text": self.cleaned_text,
            "all_scores": {k: round(v, 4) for k, v in self.all_scores.items()},
        }


class IntentClassifier:
    """TF-IDF + Logistic Regression Intent Classifier."""

    DEFAULT_THRESHOLD = 0.55
    FALLBACK_INTENT = "fallback_unknown"

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_THRESHOLD,
        ngram_range: tuple[int, int] = (1, 2),
        c_param: float = 8.0,
        random_state: int = 42,
    ):
        self.confidence_threshold = confidence_threshold
        self.ngram_range = ngram_range
        self.c_param = c_param
        self.random_state = random_state
        self.classes_: list[str] = []

        self.pipeline: Pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        preprocessor=clean_text,
                        ngram_range=self.ngram_range,
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=self.c_param,
                        max_iter=1000,
                        random_state=self.random_state,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        self.is_trained: bool = False

    def train(self, texts: list[str], labels: list[str]) -> "IntentClassifier":
        """Train the classifier pipeline on annotated texts and labels.

        Args:
            texts: List of natural language phrases.
            labels: List of intent tags corresponding to texts.

        Returns:
            Self (trained classifier instance).
        """
        if not texts or not labels:
            raise ValueError("Training requires non-empty texts and labels.")

        if len(texts) != len(labels):
            raise ValueError(
                f"Mismatch: texts length ({len(texts)}) != labels length ({len(labels)})"
            )

        unique_labels = sorted(set(labels))
        if len(unique_labels) < 2:
            raise ValueError(
                "Training requires at least 2 distinct intent classes."
            )

        self.pipeline.fit(texts, labels)
        self.classes_ = list(self.pipeline.classes_)
        self.is_trained = True
        return self

    def predict(self, text: str) -> PredictionResult:
        """Predict intent and calculate confidence for a single input text.

        Args:
            text: Raw input string from customer.

        Returns:
            PredictionResult with predicted intent, confidence score, and flag.
        """
        cleaned = clean_text(text)

        if not self.is_trained:
            return PredictionResult(
                intent=self.FALLBACK_INTENT,
                confidence=0.0,
                is_confident=False,
                cleaned_text=cleaned,
                all_scores={},
            )

        # If text is empty after cleaning
        if not cleaned:
            return PredictionResult(
                intent=self.FALLBACK_INTENT,
                confidence=0.0,
                is_confident=False,
                cleaned_text=cleaned,
                all_scores={},
            )

        # Calculate prediction probabilities
        probabilities = self.pipeline.predict_proba([cleaned])[0]
        max_idx = int(np.argmax(probabilities))
        confidence = float(probabilities[max_idx])
        predicted_tag = str(self.classes_[max_idx])

        # Map all classes to scores
        scores = {
            self.classes_[i]: float(probabilities[i])
            for i in range(len(self.classes_))
        }

        # Check threshold
        is_confident = confidence >= self.confidence_threshold

        # Explicitly treat unsupported_out_of_scope as non-confident for standard routing
        effective_intent = (
            predicted_tag if is_confident else self.FALLBACK_INTENT
        )

        return PredictionResult(
            intent=effective_intent,
            confidence=confidence,
            is_confident=is_confident,
            cleaned_text=cleaned,
            all_scores=scores,
        )
