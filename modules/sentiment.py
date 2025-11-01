# modules/sentiment.py
"""
sentiment.py

Provides robust sentiment analysis helpers for the Apple GenAI playground.

Functions:
- analyze_sentiment(text: str) -> str
    Analyze a single text string and return a human-friendly label + score.

- analyze_sentiment_batch(texts: list[str]) -> list[str]
    Batch-process multiple texts and return results in same order.

Behavior:
- If `transformers` and a model are available, use HF pipeline for accurate results.
  Model name can be controlled via environment variable SENTIMENT_MODEL (default "distilbert-base-uncased-finetuned-sst-2-english").
- If HF or torch is not available or fails, fall back to a fast heuristic-based analyzer.
- Lightweight, safe for local/dev use.
"""

from typing import List, Optional
import os
import functools
import logging

logger = logging.getLogger("apple-genai.sentiment")
logger.setLevel(logging.INFO)

# Default HF model for sentiment (small & fast)
DEFAULT_MODEL = os.getenv("SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english")

# A tiny heuristic wordlist fallback
_POSITIVE_WORDS = [
    "good","great","love","excellent","amazing","awesome","incredible","best","fantastic","satisfied","happy","pleased","impressed"
]
_NEGATIVE_WORDS = [
    "bad","hate","terrible","awful","poor","disappoint","problem","issue","slow","broken","frustrat","angry","unhappy","worst"
]

@functools.lru_cache(maxsize=1)
def _load_hf_pipeline(model_name: str):
    """
    Lazily load the Hugging Face transformers pipeline.
    Cached to avoid repeated initialization.
    Returns:
        pipeline callable or None on failure
    """
    try:
        from transformers import pipeline
        # Using device_map if available would be more advanced; keep default (CPU/GPU automatic)
        classifier = pipeline("sentiment-analysis", model=model_name)
        logger.info(f"HuggingFace sentiment pipeline loaded with model: {model_name}")
        return classifier
    except Exception as e:
        logger.warning(f"Could not load Hugging Face sentiment pipeline ({model_name}): {e}")
        return None

def _heuristic_sentiment(text: str) -> str:
    """
    Extremely fast heuristic sentiment detection.
    Returns a short descriptive string.
    """
    if not text or not text.strip():
        return "No text provided."

    lower = text.lower()
    pos_count = sum(lower.count(w) for w in _POSITIVE_WORDS)
    neg_count = sum(lower.count(w) for w in _NEGATIVE_WORDS)

    score = pos_count - neg_count
    if score > 0:
        label = "POSITIVE"
    elif score < 0:
        label = "NEGATIVE"
    else:
        label = "NEUTRAL"

    return f"Sentiment (heuristic): {label} (score: {score})"

def analyze_sentiment(text: str) -> str:
    """
    Analyze a single text and return a readable sentiment result.

    Priorities:
      1. Try Hugging Face pipeline if available.
      2. Otherwise use heuristic fallback.

    Returns:
        A string like "Sentiment: POSITIVE (score: 0.98)" or heuristic output.
    """
    if not text:
        return "No text provided."

    # Attempt HF pipeline
    hf = _load_hf_pipeline(DEFAULT_MODEL)
    if hf:
        try:
            # pipeline returns list of dicts: [{'label': 'POSITIVE', 'score': 0.99}]
            out = hf(text)
            if isinstance(out, list) and len(out) > 0:
                entry = out[0]
                label = entry.get("label", "UNKNOWN")
                score = entry.get("score")
                if score is not None:
                    return f"Sentiment: {label} (score: {score:.2f})"
                else:
                    return f"Sentiment: {label}"
            # fallback to heuristic if unexpected shape
            logger.warning("Unexpected HF pipeline output, falling back to heuristic.")
        except Exception as e:
            logger.exception(f"HuggingFace pipeline failed at runtime: {e}")

    # Fallback
    return _heuristic_sentiment(text)

def analyze_sentiment_batch(texts: List[str]) -> List[str]:
    """
    Batch analyze list of texts.
    Uses HF pipeline.batch if available (pipeline handles batching internally).
    Returns list of result strings in original order.
    """
    if not texts:
        return []

    hf = _load_hf_pipeline(DEFAULT_MODEL)
    if hf:
        try:
            outs = hf(texts)
            results: List[str] = []
            for o in outs:
                if isinstance(o, dict):
                    label = o.get("label", "UNKNOWN")
                    score = o.get("score")
                    if score is not None:
                        results.append(f"Sentiment: {label} (score: {score:.2f})")
                    else:
                        results.append(f"Sentiment: {label}")
                else:
                    results.append(str(o))
            return results
        except Exception as e:
            logger.exception(f"HuggingFace batch call failed: {e}")
            # fall through to heuristic per-item

    # Heuristic fallback per item
    return [ _heuristic_sentiment(t) for t in texts ]

# Simple CLI/test harness for quick local checks
if __name__ == "__main__":
    import sys
    examples = [
        "I love the new MacBook — battery life is fantastic!",
        "The update broke my wifi, I'm so frustrated and angry.",
        "It's okay, does what I need.",
    ]
    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:])
        print("Input:", text)
        print(analyze_sentiment(text))
    else:
        print("Running sample sentiment checks...")
        for ex in examples:
            print(">>", ex)
            print(" ->", analyze_sentiment(ex))
            print()
