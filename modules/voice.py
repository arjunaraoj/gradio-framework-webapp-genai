# modules/voice.py
"""
voice.py

Audio transcription and voice->answer helpers for the Apple GenAI Playground.

Key functions:
- transcribe_audio(audio_filepath: str, client) -> str
    Transcribe audio using the best available method (Whisper via OpenAI, local Whisper, or SpeechRecognition fallback).

- voice_to_text_and_answer(audio_filepath: str, client) -> dict
    Transcribe audio and then query the LLM for a short, helpful answer.
    Returns {"transcript": "...", "answer": "..."}

Design notes:
- This module expects an "openai client" object to be passed in (app.py creates it from OPENAI_API_KEY).
- Supports both the new OpenAI client (`openai.OpenAI`) and legacy `openai` module shapes.
- If no OpenAI client is provided, it will attempt local or fallback transcription and clearly indicate missing LLM call.
- For production, prefer Whisper via OpenAI API or a hosted/private ASR to avoid sending audio to third parties unexpectedly.
"""

from typing import Optional, Dict
import os
import logging
import tempfile

logger = logging.getLogger("apple-genai.voice")
logger.setLevel(logging.INFO)

# Preferred ASR order: OpenAI Whisper API (new client) -> legacy openai -> local whisper -> SpeechRecognition Google
def _is_new_client(client) -> bool:
    """
    Heuristic for new OpenAI client object (openai.OpenAI)
    New client often exposes `client.audio.transcriptions.create` or similar.
    """
    if client is None:
        return False
    return hasattr(client, "audio") or hasattr(client, "chat")  # crude but useful

def _is_legacy_client(client) -> bool:
    """
    Heuristic for legacy openai module
    """
    if client is None:
        return False
    return hasattr(client, "Audio") or hasattr(client, "Whisper") or hasattr(client, "ChatCompletion") or hasattr(client, "Speech") or hasattr(client, "transcriptions") or hasattr(client, "transcribe")

def _try_whisper_openai_new(client, audio_filepath: str) -> Optional[str]:
    """
    Try using new OpenAI client audio transcription path.
    The exact SDK name/shape can vary; handle common patterns.
    Returns transcript or None on failure.
    """
    try:
        # Many new SDKs expose client.audio.transcriptions.create or client.audio.transcriptions.transcribe
        if hasattr(client, "audio") and hasattr(client.audio, "transcriptions"):
            # Example usage: client.audio.transcriptions.create(file=..., model="whisper-1")
            with open(audio_filepath, "rb") as af:
                resp = client.audio.transcriptions.create(model="whisper-1", file=af)
            # resp may have .text or ['text']
            if hasattr(resp, "text"):
                return resp.text
            if isinstance(resp, dict) and "text" in resp:
                return resp["text"]
            # fallback: string cast
            return str(resp)
        # Some SDK variations may provide client.audio.transcribe(...)
        if hasattr(client, "transcriptions") and hasattr(client.transcriptions, "create"):
            with open(audio_filepath, "rb") as af:
                resp = client.transcriptions.create(model="whisper-1", file=af)
            if hasattr(resp, "text"):
                return resp.text
            if isinstance(resp, dict) and "text" in resp:
                return resp["text"]
            return str(resp)
    except Exception as e:
        logger.warning(f"New OpenAI client Whisper attempt failed: {e}")
    return None

def _try_whisper_openai_legacy(client, audio_filepath: str) -> Optional[str]:
    """
    Try the legacy openai package transcription route.
    """
    try:
        # The legacy openai may support openai.Audio.transcriptions.create or openai.Audio.transcribe (varies)
        # The most common form used historically: openai.Audio.transcribe("whisper-1", file)
        # Or openai.Whisper.create(...)
        if hasattr(client, "Audio") and hasattr(client.Audio, "transcribe"):
            with open(audio_filepath, "rb") as af:
                resp = client.Audio.transcribe("whisper-1", af)
            # resp_text candidates
            if isinstance(resp, dict) and "text" in resp:
                return resp["text"]
            if hasattr(resp, "text"):
                return resp.text
            return str(resp)
        # fallback: try ChatCompletion with audio (unlikely). Skip if not present.
    except Exception as e:
        logger.warning(f"Legacy OpenAI whisper attempt failed: {e}")
    return None

def _try_local_whisper(audio_filepath: str) -> Optional[str]:
    """
    Attempt to use local 'whisper' (OpenAI's whisper package) if installed.
    This code tries `import whisper` and runs model.transcribe().
    Note: local Whisper can be slow and requires GPU for decent speed.
    """
    try:
        import whisper
        model = whisper.load_model("small")  # choose size per your machine: tiny, base, small, medium, large
        result = model.transcribe(audio_filepath)
        text = result.get("text") if isinstance(result, dict) else None
        if text:
            return text
        # sometimes result is a string or object
        return str(result)
    except Exception as e:
        logger.warning(f"Local whisper not available or failed: {e}")
    return None

def _try_speechrecognition_google(audio_filepath: str) -> Optional[str]:
    """
    Fallback using SpeechRecognition library and Google Web Speech (convenient but transmits audio).
    """
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(audio_filepath) as source:
            audio = r.record(source)
        # Google Recognizer
        text = r.recognize_google(audio)
        return text
    except Exception as e:
        logger.warning(f"SpeechRecognition fallback failed: {e}")
    return None

def transcribe_audio(audio_filepath: str, client=None) -> str:
    """
    Try multiple transcription backends in order of preference.
    Returns a string transcript or raises/returns an error-indicative string.
    """
    if not audio_filepath or not os.path.exists(audio_filepath):
        return "No audio file provided or file does not exist."

    # 1) Try new OpenAI client Whisper
    if client and _is_new_client(client):
        try:
            txt = _try_whisper_openai_new(client, audio_filepath)
            if txt:
                return txt
        except Exception as e:
            logger.warning(f"New-client Whisper attempt raised: {e}")

    # 2) Try legacy openai package
    if client and _is_legacy_client(client):
        try:
            txt = _try_whisper_openai_legacy(client, audio_filepath)
            if txt:
                return txt
        except Exception as e:
            logger.warning(f"Legacy-client Whisper attempt raised: {e}")

    # 3) Try local whisper if installed
    txt = _try_local_whisper(audio_filepath)
    if txt:
        return txt

    # 4) Fallback to SpeechRecognition (Google)
    txt = _try_speechrecognition_google(audio_filepath)
    if txt:
        return txt

    # Final fallback: return helpful message
    return "Transcription failed: no ASR backend succeeded. Install OpenAI client, local whisper, or SpeechRecognition."

def _llm_answer_from_transcript(transcript: str, client=None, max_tokens: int = 220) -> str:
    """
    Given a transcript string, ask the LLM to generate a concise answer/summary.
    Supports both new & legacy client shapes.
    """
    if not transcript:
        return "No transcript available to generate an answer."

    if client is None:
        return "Transcript: " + transcript + "\n\n(No LLM client configured to generate an answer.)"

    system_prompt = (
        "You are Siri+ assistant. Provide a short, concise, helpful answer or summary based on the user's spoken input. "
        "If the audio is a question, answer the question. If it is a request, provide the best next steps."
    )

    try:
        if _is_new_client(client):
            # New client: try chat completions create
            try:
                resp = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": transcript}
                    ],
                    max_tokens=max_tokens,
                    temperature=0.2,
                )
                # Access common shapes
                try:
                    return resp.choices[0].message.content.strip()
                except Exception:
                    # fallback shapes
                    if isinstance(resp, dict) and "choices" in resp and len(resp["choices"]) > 0:
                        c = resp["choices"][0]
                        if isinstance(c, dict) and "message" in c and "content" in c["message"]:
                            return c["message"]["content"].strip()
                        if "text" in c:
                            return c["text"].strip()
                    return str(resp)
            except Exception as e:
                logger.warning(f"New-client LLM chat attempt failed: {e}")
                # fall through to legacy attempt
        if _is_legacy_client(client):
            try:
                resp = client.ChatCompletion.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": transcript}
                    ],
                    max_tokens=max_tokens,
                    temperature=0.2,
                )
                try:
                    return resp.choices[0].message.get("content", "").strip()
                except Exception:
                    try:
                        return resp.choices[0].text.strip()
                    except Exception:
                        return str(resp)
            except Exception as e:
                logger.warning(f"Legacy-client LLM chat attempt failed: {e}")
    except Exception as e:
        logger.exception("Unexpected error in _llm_answer_from_transcript")
        return f"LLM error: {e}"

    return "LLM attempts failed or not supported by provided client."

def voice_to_text_and_answer(audio_filepath: str, client=None) -> Dict[str, str]:
    """
    End-to-end helper:
    - Transcribe audio using transcribe_audio()
    - Generate an LLM answer (if client available)
    Returns a dict: {"transcript": "...", "answer": "..."}
    """
    transcript = transcribe_audio(audio_filepath, client)
    # If client provided, we'll attempt to produce an LLM answer; otherwise return transcript and a note.
    answer = _llm_answer_from_transcript(transcript, client) if client else "No LLM client configured to produce an answer."
    return {"transcript": transcript, "answer": answer}

# Small helper to produce a combined plain text for Gradio display
def voice_to_display_text(audio_filepath: str, client=None) -> str:
    """
    Converts the dict returned by voice_to_text_and_answer into a readable string for UI display.
    """
    out = voice_to_text_and_answer(audio_filepath, client)
    transcript = out.get("transcript", "")
    answer = out.get("answer", "")
    display = f"Transcript:\n{transcript}\n\nAnswer:\n{answer}"
    return display

# CLI quick-test
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        print("Usage: python modules/voice.py <audio_filepath>")
        sys.exit(1)
    audio = sys.argv[1]
    # Attempt to read OPENAI_API_KEY from env and instantiate minimal client if possible
    try:
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_KEY")
        client = OpenAI(api_key=key) if key else None
    except Exception:
        try:
            import openai
            openai.api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_KEY")
            client = openai
        except Exception:
            client = None

    print("Transcribing and answering:", audio)
    result = voice_to_text_and_answer(audio, client)
    print("Transcript:\n", result["transcript"])
    print("\nAnswer:\n", result["answer"])
