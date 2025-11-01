# modules/__init__.py
"""
Apple GenAI Modules Package
===========================

This init file makes the 'modules' folder a Python package and provides
common setup shared across all modules:
  - Loads .env (OPENAI_API_KEY, etc.) once
  - Configures logging with consistent format
  - Exposes convenience imports for direct module use

Modules included:
    - sentiment.py   : Text sentiment analysis (Hugging Face or heuristic)
    - chatbot.py     : AppleCare GenAI assistant (OpenAI)
    - isketch.py     : Sketch-to-render pipeline (Stable Diffusion)
    - voice.py       : Siri+ voice transcription & LLM summary

Usage:
    from modules import analyze_sentiment, apple_support_response, generate_render, voice_to_text_and_answer

The OPENAI_API_KEY will be automatically loaded from your `.env` file at import time.
"""

import os
import logging
from dotenv import load_dotenv

# --- Environment setup ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")

# --- Logging setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("apple-genai")
logger.info("Apple GenAI modules initialized.")

# --- Lazy imports for convenience ---
try:
    from .sentiment import analyze_sentiment, analyze_sentiment_batch
    from .chatbot import apple_support_response, apple_support_stream
    from .isketch import generate_render, generate_render_stub
    from .voice import voice_to_text_and_answer, transcribe_audio
except Exception as e:
    logger.warning(f"Lazy import failed: {e}")

# --- Utility: simple OpenAI client builder ---
def get_openai_client():
    """
    Build an OpenAI client using the current OPENAI_API_KEY.
    Returns:
        A valid client (OpenAI() or legacy openai module) or None if not configured.
    """
    key = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")
    if not key:
        logger.warning("OPENAI_API_KEY not found in environment.")
        return None
    try:
        # Try new OpenAI SDK
        from openai import OpenAI
        return OpenAI(api_key=key)
    except Exception:
        try:
            # Fallback to legacy openai
            import openai
            openai.api_key = key
            return openai
        except Exception as e:
            logger.error(f"Failed to create OpenAI client: {e}")
            return None

# --- Public package metadata ---
__all__ = [
    "analyze_sentiment",
    "analyze_sentiment_batch",
    "apple_support_response",
    "apple_support_stream",
    "generate_render",
    "generate_render_stub",
    "voice_to_text_and_answer",
    "transcribe_audio",
    "get_openai_client",
]

# Friendly startup message
logger.info("Modules ready — Sentiment, Chatbot, iSketch, Voice loaded successfully.")
