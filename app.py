# app.py
"""
Apple GenAI Playground - entrypoint (app.py)
- Loads OPENAI_API_KEY from .env
- Initializes OpenAI client (new SDK style)
- Builds a Gradio Blocks UI with tabs:
  * Feedback Sentiment
  * AppleCare Chatbot (OpenAI)
  * iSketch (image stub)
  * Siri+ Voice (transcribe + answer)
- Designed to be "real-time" (fast responses, chat-style UI).
- Replace module internals with your models/pipelines as needed.
"""

import os
import logging
from dotenv import load_dotenv
import gradio as gr

# Load env variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or os.getenv("OPEN_AI_KEY")

# Setup basic logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("apple-genai")

if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY / OPEN_AI_KEY not found in environment. Chatbot and voice features will be disabled.")

# Prefer the new OpenAI SDK client when available.
# If you prefer the legacy 'openai' package usage, switch accordingly.
try:
    # Newer OpenAI client
    from openai import OpenAI
    openai_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
    logger.info("Initialized OpenAI client (openai.OpenAI).")
except Exception as e:
    logger.warning(f"Could not initialize OpenAI.OpenAI client: {e}. Trying fallback to 'openai' package.")
    openai_client = None
    try:
        import openai
        openai.api_key = OPENAI_API_KEY
        openai_client = openai
        logger.info("Initialized fallback OpenAI client (openai).")
    except Exception as e2:
        logger.error(f"Fallback OpenAI initialization failed: {e2}")
        openai_client = None

# Import modular functions (these should exist in modules/)
# Each module should have the expected function signature:
# - modules.sentiment.analyze_sentiment(feedback: str) -> str
# - modules.chatbot.apple_support_response(message: str, client) -> str
# - modules.isketch.generate_render_stub(image) -> PIL.Image
# - modules.voice.voice_to_text_and_answer(audio_filepath: str, client) -> str
try:
    from modules.sentiment import analyze_sentiment
except Exception as e:
    logger.warning(f"Could not import sentiment module: {e}. Using fallback inline function.")

    def analyze_sentiment(feedback: str) -> str:
        if not feedback:
            return "No feedback provided."
        # trivial heuristic fallback
        lower = feedback.lower()
        positives = ["good", "great", "love", "excellent", "amazing"]
        negatives = ["bad", "hate", "terrible", "awful", "disappoint"]
        score = sum(lower.count(w) for w in positives) - sum(lower.count(w) for w in negatives)
        label = "NEUTRAL" if score == 0 else ("POSITIVE" if score > 0 else "NEGATIVE")
        return f"Sentiment (heuristic): {label} (score: {score})"

try:
    from modules.chatbot import apple_support_response
except Exception as e:
    logger.warning(f"Could not import chatbot module: {e}. Using local fallback.")

    def apple_support_response(message: str, client) -> str:
        if not message:
            return "Please enter a question."
        if client is None:
            return "OpenAI client not configured. Set OPENAI_API_KEY in .env."
        # Attempt to use new client if available
        try:
            # If using OpenAI(OpenAI) client (new SDK)
            if hasattr(client, "chat"):
                resp = client.chat.completions.create(
                    model="gpt-4o",  # change to your available model
                    messages=[
                        {"role": "system", "content": "You are an AppleCare assistant. Answer concisely and helpfully."},
                        {"role": "user", "content": message}
                    ],
                    max_tokens=300,
                    temperature=0.2,
                )
                # New SDK returns nested structure
                return resp.choices[0].message.content.strip()
            else:
                # Fallback to legacy openai.ChatCompletion.create
                resp = client.ChatCompletion.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "You are an AppleCare assistant. Answer concisely and helpfully."},
                        {"role": "user", "content": message}
                    ],
                    max_tokens=300,
                    temperature=0.2,
                )
                return resp.choices[0].message.get("content", "").strip()
        except Exception as ex:
            logger.exception("OpenAI request failed")
            return f"OpenAI error: {ex}"

try:
    from modules.isketch import generate_render_stub
except Exception as e:
    logger.warning(f"Could not import isketch module: {e}. Using placeholder function.")

    from PIL import Image, ImageOps
    def generate_render_stub(image):
        # simple auto-contrast + frame to simulate a "render"
        if image is None:
            img = Image.new("RGB", (512, 512), color=(240, 240, 240))
            return img
        try:
            img = image.convert("RGB")
            img = ImageOps.autocontrast(img, cutoff=2)
            img = ImageOps.expand(img, border=12, fill=(255,255,255))
            return img
        except Exception:
            return image

try:
    from modules.voice import voice_to_text_and_answer
except Exception as e:
    logger.warning(f"Could not import voice module: {e}. Using basic fallback.")

    def voice_to_text_and_answer(audio_filepath: str, client) -> str:
        # Minimal fallback: acknowledge file and indicate missing implementation
        if not audio_filepath:
            return "No audio uploaded."
        base_name = os.path.basename(audio_filepath)
        msg = f"Received audio: {base_name}\n\n"
        if client is None:
            msg += "(OpenAI client not configured — transcript & answer unavailable.)"
        else:
            msg += "(ASR + LLM logic not implemented in fallback.)"
        return msg

# Build Gradio UI
with gr.Blocks(title="Apple GenAI Playground", theme="soft") as demo:
    gr.Markdown("# 🍏 Apple GenAI Playground\nInteractive demos for Gradio + OpenAI\n\n**Tip:** Put your OpenAI key in `.env` as `OPENAI_API_KEY`.")
    with gr.Tabs():
        # ----- Feedback Sentiment Tab -----
        with gr.TabItem("Feedback Sentiment"):
            gr.Markdown("### Customer feedback sentiment — fast & simple")
            feedback_input = gr.Textbox(placeholder="Paste feedback... e.g. 'I love the new MacBook battery life!'", label="Customer Feedback", lines=4)
            sentiment_output = gr.Textbox(label="Sentiment")
            analyze_btn = gr.Button("Analyze")
            analyze_btn.click(fn=analyze_sentiment, inputs=feedback_input, outputs=sentiment_output)

        # ----- AppleCare Chatbot Tab -----
        with gr.TabItem("AppleCare Chatbot"):
            gr.Markdown("### AppleCare GenAI — powered by OpenAI. Keep answers concise.")
            chatbot = gr.Chatbot(label="AppleCare Chat")
            user_msg = gr.Textbox(placeholder="Ask about iPhone, Mac, or AppleCare...", label="Your question")
            send_btn = gr.Button("Send")

            # Simple stateful pattern: append user message and bot response to chat history
            def _send_and_get_reply(message, chat_history):
                # chat_history is a list of lists: [[user, bot], ...] or empty
                if not message:
                    return chat_history + [["", "Please type a question."]]
                answer = apple_support_response(message, openai_client)
                # Append and return updated history
                new_history = chat_history + [[message, answer]]
                return new_history

            send_btn.click(fn=_send_and_get_reply, inputs=[user_msg, chatbot], outputs=chatbot)

        # ----- iSketch Tab -----
        with gr.TabItem("iSketch (Design Stub)"):
            gr.Markdown("### Upload a rough sketch and get a quick 'render' preview (stub). Replace stub with Stable Diffusion or internal pipeline.")
            sketch_in = gr.Image(type="pil", label="Upload Sketch")
            render_out = gr.Image(type="pil", label="Generated Render")
            render_btn = gr.Button("Generate Render")
            render_btn.click(fn=generate_render_stub, inputs=sketch_in, outputs=render_out)

        # ----- Siri+ Voice Tab -----
        with gr.TabItem("Siri+ Voice"):
            gr.Markdown("### Upload audio — transcribe and get a short answer (requires OpenAI key for LLM).")
            audio_in = gr.Audio(source="upload", type="filepath", label="Upload or record audio")
            voice_out = gr.Textbox(label="Transcript & Answer", lines=6)
            voice_btn = gr.Button("Transcribe & Answer")

            def _voice_workflow(audio_filepath):
                return voice_to_text_and_answer(audio_filepath, openai_client)

            voice_btn.click(fn=_voice_workflow, inputs=audio_in, outputs=voice_out)

    # Footer / helpful notes
    gr.Markdown(
        """
        **Developer notes**
        - Make sure `.env` contains `OPENAI_API_KEY=your_key`.
        - To run locally: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python app.py`
        - For production: containerize (Dockerfile provided) and set environment variables securely.
        """
    )

if __name__ == "__main__":
    # Launch Gradio with default settings — change launch args for production (server_name, server_port, auth, ssl)
    demo.launch(share=False)
