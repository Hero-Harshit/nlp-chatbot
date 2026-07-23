"""Text preprocessing and normalization utilities."""

import re

# Common contractions dictionary for conversational normalization
CONTRACTIONS = {
    r"\bi'm\b": "i am",
    r"\bwe're\b": "we are",
    r"\byou're\b": "you are",
    r"\bthey're\b": "they are",
    r"\bit's\b": "it is",
    r"\bthat's\b": "that is",
    r"\bwhat's\b": "what is",
    r"\bwhere's\b": "where is",
    r"\bhow's\b": "how is",
    r"\bwho's\b": "who is",
    r"\bcan't\b": "cannot",
    r"\bcannot\b": "cannot",
    r"\bdon't\b": "do not",
    r"\bdoesn't\b": "does not",
    r"\bdidn't\b": "did not",
    r"\bwon't\b": "will not",
    r"\bwouldn't\b": "would not",
    r"\bshouldn't\b": "should not",
    r"\bcouldn't\b": "could not",
    r"\bisn't\b": "is not",
    r"\baren't\b": "are not",
    r"\bwasn't\b": "was not",
    r"\bweren't\b": "were not",
    r"\bhasn't\b": "has not",
    r"\bhaven't\b": "have not",
    r"\bhadn't\b": "had not",
    r"\blet's\b": "let us",
    r"\bi'll\b": "i will",
    r"\byou'll\b": "you will",
    r"\bwe'll\b": "we will",
    r"\bi've\b": "i have",
    r"\byou've\b": "you have",
    r"\bwe've\b": "we have",
}


def expand_contractions(text: str) -> str:
    """Expand common English contractions for consistent representation."""
    expanded = text
    for pattern, replacement in CONTRACTIONS.items():
        expanded = re.sub(pattern, replacement, expanded, flags=re.IGNORECASE)
    return expanded


def clean_text(text: str | None) -> str:
    """Normalize and clean user input text.

    Args:
        text: Raw input string.

    Returns:
        Cleaned, lowercased, and whitespace-normalized string.
    """
    if not text or not isinstance(text, str):
        return ""

    # Convert to lowercase
    normalized = text.strip().lower()

    # Expand contractions
    normalized = expand_contractions(normalized)

    # Replace hyphens and underscores with spaces
    normalized = re.sub(r"[-_]", " ", normalized)

    # Remove non-alphanumeric characters except basic spaces
    normalized = re.sub(r"[^\w\s]", " ", normalized)

    # Normalize multiple whitespaces into a single space
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return normalized
