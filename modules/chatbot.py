# modules/chatbot.py
"""
chatbot.py
AppleCare Chatbot helpers.

Functions:
- apple_support_response(message: str, client) -> str
    * Sends a single request to OpenAI and returns the assistant's reply as a string.
    * Works with either the new OpenAI(OpenAI) client or the legacy openai package.

- apple_support_stream(message: str, client)
    * A generator that yields token strings as they stream from the model.
    * Useful for real-time UIs that want incremental output.
    * Yields dicts of form: {"type": "token", "text": "<token>"} or {"type":"error","text":"..."}.

Usage:
    from openai import OpenAI
    client = OpenAI(api_key=...)
    reply = apple_support_response("How do I reset my iPhone?", client)

    # For streaming:
    for chunk in apple_support_stream("How do I reset my iPhone?", client):
        print(chunk["text"], end="", flush=True)
"""

from typing import Generator, Optional, Dict
import logging
import time

logger = logging.getLogger("apple-genai.chatbot")
logger.setLevel(logging.INFO)

# Default model (change to your available / preferred model)
MODEL = "gpt-4o"

def _is_new_client(client) -> bool:
    """
    Heuristic to detect the "new" OpenAI client (openai.OpenAI).
    The new client typically exposes `client.chat` or `client.chat.completions.create`.
    """
    if client is None:
        return False
    # New client often has attribute 'chat' with .completions.create
    return hasattr(client, "chat") and hasattr(client.chat, "completions")

def _is_legacy_client(client) -> bool:
    """Detect the legacy openai module (openai)."""
    if client is None:
        return False
    # legacy client exposes ChatCompletion.create
    return hasattr(client, "ChatCompletion") or hasattr(client, "chat_completions") or hasattr(client, "Completion")

def apple_support_response(message: str, client) -> str:
    """
    Send message to OpenAI and return assistant response as a single string.

    Args:
        message: user message string
        client: initialized OpenAI client (new SDK instance) OR the legacy openai module

    Returns:
        assistant reply string
    """
    if not message:
        return "Please enter a question for AppleCare."

    if client is None:
        return "OpenAI client not configured. Set OPENAI_API_KEY in your environment."

    system_prompt = (
        "You are AppleCare assistant. Answer concisely, politely, and provide steps where appropriate. "
        "If the user asks something you can't answer, say you don't have that info and suggest contacting Apple support."
    )

    try:
        if _is_new_client(client):
            # New OpenAI client API surface (openai.OpenAI)
            # Note: The exact return structure can vary across SDK versions — this tries to be robust.
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                max_tokens=400,
                temperature=0.2,
            )
            # Try multiple safe access patterns
            try:
                # Preferred: choices -> [0] -> message -> content
                return resp.choices[0].message.content.strip()
            except Exception:
                # Some SDK shapes: resp.choices[0].text
                try:
                    return resp.choices[0].text.strip()
                except Exception:
                    # fallback to string cast
                    return str(resp)
        elif _is_legacy_client(client):
            # Legacy openai usage (openai.ChatCompletion.create)
            resp = client.ChatCompletion.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                max_tokens=400,
                temperature=0.2,
            )
            # Typical shape for legacy: resp.choices[0].message['content'] or resp.choices[0].text
            try:
                return resp.choices[0].message.get("content", "").strip()
            except Exception:
                try:
                    return resp.choices[0].text.strip()
                except Exception:
                    return str(resp)
        else:
            logger.error("Unknown client type passed to apple_support_response.")
            return "OpenAI client type not recognized."
    except Exception as e:
        logger.exception("Error while calling OpenAI in apple_support_response")
        return f"OpenAI error: {e}"


def apple_support_stream(message: str, client) -> Generator[Dict, None, None]:
    """
    Stream response tokens from OpenAI as they arrive.

    This returns a generator that yields small dicts:
      - {"type":"token","text":"..."} for incremental tokens
      - {"type":"done"} when complete
      - {"type":"error","text":"..."} on error

    How to use (console):
        for chunk in apple_support_stream("How do I reset my iPhone?", client):
            if chunk["type"] == "token":
                print(chunk["text"], end="", flush=True)

    How to use (Gradio):
        - You can accumulate tokens into a string and update the chat UI incrementally.
    """
    if not message:
        yield {"type": "error", "text": "Empty message provided."}
        return

    if client is None:
        yield {"type": "error", "text": "OpenAI client not configured (OPENAI_API_KEY missing)."}
        return

    system_prompt = (
        "You are AppleCare assistant. Answer concisely and helpfully. Provide step-by-step instructions when appropriate."
    )

    try:
        if _is_new_client(client):
            # New OpenAI SDK - try streaming via `stream=True` if supported.
            # NOTE: SDK shapes vary. Many new clients support streaming via `.stream` or `create(..., stream=True)`.
            try:
                # Preferred pattern for streaming with the new client if available:
                stream_iter = client.chat.completions.stream(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": message}
                    ],
                    max_tokens=400,
                    temperature=0.2,
                )
                # stream_iter yields events; adapt them to simple token messages
                for event in stream_iter:
                    # event structure varies; try to be resilient
                    try:
                        # event.delta or event.choices[0].delta?
                        # Many event objects include .choices; attempt to pull text incrementally
                        if hasattr(event, "choices"):
                            for ch in event.choices:
                                delta = getattr(ch, "delta", None)
                                if delta:
                                    txt = getattr(delta, "content", None) or delta.get("content") if isinstance(delta, dict) else None
                                    if txt:
                                        yield {"type": "token", "text": txt}
                                else:
                                    # fallback: maybe 'text' present
                                    txt2 = getattr(ch, "text", None) or ch.get("text") if isinstance(ch, dict) else None
                                    if txt2:
                                        yield {"type": "token", "text": txt2}
                        else:
                            # fallback: stringify event
                            evstr = str(event)
                            yield {"type": "token", "text": evstr}
                    except Exception:
                        yield {"type": "token", "text": ""}
                yield {"type": "done"}
                return
            except AttributeError:
                # No streaming support via this path; fall back to non-stream call
                logger.info("Streaming not supported via new client interface; falling back to non-stream call.")
                reply = apple_support_response(message, client)
                yield {"type": "token", "text": reply}
                yield {"type": "done"}
                return
        elif _is_legacy_client(client):
            # Legacy openai streaming API
            try:
                # Create streaming completion
                stream = client.ChatCompletion.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": message}
                    ],
                    max_tokens=400,
                    temperature=0.2,
                    stream=True
                )
                # stream is an iterator of chunks (deltas)
                for chunk in stream:
                    # chunk usually has structure: {'choices': [{'delta': {'content': '...'}, 'finish_reason': None}], ...}
                    try:
                        choices = chunk.get("choices", [])
                        for ch in choices:
                            delta = ch.get("delta", {})
                            txt = delta.get("content")
                            if txt:
                                yield {"type": "token", "text": txt}
                            # If finish_reason is set, signal done
                            if ch.get("finish_reason"):
                                yield {"type": "done"}
                                return
                    except Exception:
                        # If chunk is unexpected, just yield its string
                        yield {"type": "token", "text": str(chunk)}
                # If loop exits, mark done
                yield {"type": "done"}
                return
            except Exception as e:
                # If streaming fails, fallback to non-stream call
                logger.warning(f"Streaming request failed (legacy client): {e}. Falling back to single response.")
                reply = apple_support_response(message, client)
                yield {"type": "token", "text": reply}
                yield {"type": "done"}
                return
        else:
            yield {"type": "error", "text": "OpenAI client type not recognized for streaming."}
            return
    except Exception as e:
        logger.exception("Exception during apple_support_stream")
        yield {"type": "error", "text": f"OpenAI streaming error: {e}"}
        return


if __name__ == "__main__":
    # Quick manual test (requires a properly initialized client)
    # Example usage:
    # python -c "from modules.chatbot import apple_support_response, apple_support_stream; import os; from openai import OpenAI; c=OpenAI(api_key=os.environ.get('OPENAI_API_KEY')); print(apple_support_response('How to force restart an iPhone?', c))"
    print("chatbot module loaded. Import apple_support_response or apple_support_stream in your app.")
