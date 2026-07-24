"""Model training and evaluation CLI script."""

import argparse
import logging
import sys
from pathlib import Path

# Ensure stdout/stderr handle Unicode paths gracefully on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure root workspace directory is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

from support_sphere.config import Config
from support_sphere.nlp.dataset_loader import load_intents_dataset
from support_sphere.nlp.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
)
logger = logging.getLogger("train_model")


def train_and_evaluate(
    dataset_path: Path,
    model_path: Path,
    metadata_path: Path,
    confidence_threshold: float,
) -> None:
    """Validate dataset, train classifier, evaluate cross-validation performance, and save."""
    logger.info("Step 1: Loading and validating dataset from %s", dataset_path)
    intents, dataset_hash = load_intents_dataset(dataset_path)

    texts: list[str] = []
    labels: list[str] = []

    for item in intents:
        tag = item["tag"]
        for pattern in item["patterns"]:
            texts.append(pattern)
            labels.append(tag)

    logger.info(
        "Dataset validated successfully: %d total training patterns across %d intent classes.",
        len(texts),
        len(intents),
    )

    logger.info("Step 2: Training scikit-learn TF-IDF + LogisticRegression model...")
    classifier, _metadata = ModelRegistry.train_from_dataset(
        dataset_path=dataset_path,
        model_path=model_path,
        metadata_path=metadata_path,
        confidence_threshold=confidence_threshold,
    )

    logger.info("Step 3: Evaluating model performance...")
    # Check predictions on training patterns
    preds = [classifier.predict(t).intent for t in texts]
    print("\n" + "=" * 60)
    print("        SUPPORT SPHERE AI - MODEL TRAINING EVALUATION")
    print("=" * 60)
    print("\n[Notice: Training set performance shown below. Small datasets should")
    print(" distinguish training checks from cross-validation generalization.]\n")

    report = classification_report(labels, preds, zero_division=0)
    print(report)

    # 5-fold Stratified Cross-Validation on the pipeline
    try:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(classifier.pipeline, texts, labels, cv=cv, scoring="accuracy")
        print(f"5-Fold Cross-Validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"Per-fold scores: {[round(s, 4) for s in cv_scores]}")
    except (ValueError, RuntimeError) as e:
        logger.warning("Cross-validation warning: %s", e)

    print("\n" + "=" * 60)
    print(f"Model saved to:    {model_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"Dataset SHA-256:   {dataset_hash}")
    print(f"Confidence cutoff: {classifier.confidence_threshold}")
    print("=" * 60 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SupportSphere AI intent classifier.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Config.INTENTS_DATA_PATH,
        help="Path to intents.json",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Config.MODEL_FILE,
        help="Destination path for .joblib model",
    )
    parser.add_argument(
        "--meta-out",
        type=Path,
        default=Config.MODEL_METADATA_FILE,
        help="Destination path for model_metadata.json",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=Config.CONFIDENCE_THRESHOLD,
        help="Confidence cutoff threshold (0.0 to 1.0)",
    )
    args = parser.parse_args()

    train_and_evaluate(
        dataset_path=args.dataset,
        model_path=args.model_out,
        metadata_path=args.meta_out,
        confidence_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
