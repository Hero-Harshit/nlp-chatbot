"""Detailed evaluation script for SupportSphere AI intent classifier."""

import sys
from pathlib import Path

# Ensure stdout/stderr handle Unicode paths gracefully on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from support_sphere.config import Config
from support_sphere.nlp.model_registry import ModelRegistry

TEST_QUERIES = [
    # In-scope queries
    ("hello there!", "greeting"),
    ("where is my order NC1001", "order_tracking"),
    ("how many days does standard shipping take?", "shipping_delivery_times"),
    ("is shipping free over 50 dollars?", "shipping_charges"),
    ("can I return items within 30 days?", "return_policy"),
    ("how long until my refund appears in my bank?", "refund_policy"),
    ("I want to cancel order NC1001", "order_cancellation"),
    ("can I pay using Apple Pay or PayPal?", "payment_methods"),
    ("are these products covered by warranty?", "product_information"),
    ("I forgot my password and cannot sign in", "account_login"),
    ("can I speak to a live human representative?", "contact_human"),
    ("what time are you open on Saturday?", "business_hours"),
    ("thank you so much for your help!", "thank_you"),
    ("goodbye, have a nice day!", "goodbye"),
    # Out of scope queries (should trigger fallback/unsupported)
    ("write me a poem about space exploration", "fallback_unsupported"),
    ("what is the weather like in Paris right now?", "fallback_unsupported"),
    ("who is the president of Canada?", "fallback_unsupported"),
]


def run_evaluation() -> None:
    """Run evaluation against defined test queries."""
    print("=" * 70)
    print("       SUPPORT SPHERE AI - DETAILED EVALUATION REPORT")
    print("=" * 70)

    classifier = ModelRegistry.load_or_train(
        dataset_path=Config.INTENTS_DATA_PATH,
        model_path=Config.MODEL_FILE,
        metadata_path=Config.MODEL_METADATA_FILE,
        confidence_threshold=Config.CONFIDENCE_THRESHOLD,
    )

    metadata = ModelRegistry.load_metadata(Config.MODEL_METADATA_FILE) or {}
    print(f"Model Training Date: {metadata.get('trained_at', 'N/A')}")
    print(f"Total Training Samples: {metadata.get('num_samples', 'N/A')}")
    print(f"Total Intent Classes:   {metadata.get('num_classes', 'N/A')}")
    print(f"Confidence Threshold:   {classifier.confidence_threshold}")
    print("-" * 70)
    print(f"{'Query':<45} | {'Predicted':<20} | {'Conf':<6} | {'Status'}")
    print("-" * 70)

    passed = 0
    for query, expected_intent in TEST_QUERIES:
        pred = classifier.predict(query)
        if expected_intent == "fallback_unsupported":
            status = "PASS" if not pred.is_confident or pred.intent in ("unsupported_out_of_scope", "fallback_unknown") else "WARN"
        else:
            status = "PASS" if pred.intent == expected_intent and pred.is_confident else "FAIL"

        if status == "PASS":
            passed += 1

        print(f"{query[:43]:<45} | {pred.intent:<20} | {pred.confidence:<6.2f} | {status}")

    print("-" * 70)
    print(f"Test Queries Evaluated: {len(TEST_QUERIES)}")
    print(f"Accurate Routing Count: {passed}/{len(TEST_QUERIES)} ({passed / len(TEST_QUERIES) * 100:.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    run_evaluation()
