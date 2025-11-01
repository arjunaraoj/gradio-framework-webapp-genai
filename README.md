# Apple GenAI — Gradio Playground

## What this repo contains
* `app.py` — Main Gradio entrypoint. Loads `.env`, initializes OpenAI client, and composes the UI (Feedback, Chatbot, iSketch, Voice).
* `modules/`
  * `__init__.py` — Loads env, configures logging, exposes convenience imports and `get_openai_client()`.
  * `chatbot.py` — AppleCare assistant helpers (single-response + streaming support).
  * `sentiment.py` — Hugging Face sentiment pipeline with heuristic fallback and batch helpers.
  * `isketch.py` — Sketch → render (Stable Diffusion img2img) with GPU detection and safety checks.
  * `voice.py` — ASR + LLM answer flow: OpenAI Whisper (preferred), local Whisper, or SpeechRecognition fallback.
* `assets/placeholder.png` — placeholder image used by iSketch stub.
* `.env.example` — example environment file.
* `requirements.txt` — Python dependencies.
* `Dockerfile` — containerize the app for production/dev.
* `README.md` — this file.

## Quickstart (run locally)
1. **Clone**
git clone https://github.com/your-org/apple-genai.git
cd apple-genai
2. **Create `.env`**

cp .env.example .env
# Edit .env and set your OpenAI key:
# OPENAI_API_KEY=sk-...
> The app recognizes `OPENAI_API_KEY` (preferred). It also accepts `OPEN_AI_KEY` as a fallback.
3. **Create virtual environment & install**
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows PowerShell
pip install -r requirements.txt

4. **Run**
python app.py
Open the URL printed by Gradio (usually `http://localhost:7860`).
## Docker (quick)
Build and run with your `.env` file:
docker build -t apple-genai .
docker run -p 7860:7860 --env-file .env apple-genai

## Usage & Examples
### Feedback Sentiment
* Paste a customer comment and press **Analyze**.
* Uses HF `distilbert` by default when available; otherwise a fast heuristic.
### AppleCare Chatbot
* Type a question (e.g., *"How do I reset my iPhone?"*).
* Requires `OPENAI_API_KEY` to talk to OpenAI models (supports both new and legacy client shapes).
* `modules/chatbot.py` includes `apple_support_stream()` for token-by-token UIs.
### iSketch (Design)
* Upload a sketch image; press **Generate Render**.
* By default `isketch.py` attempts to use a Stable Diffusion img2img pipeline. If unavailable, a stylized placeholder is returned. Tune prompt, strength, or model via environment variables:
  * `ISKETCH_MODEL` — model id
  * `ISKETCH_PROMPT` — default prompt
### Siri+ Voice
* Upload recorded audio (WAV/MP3).
* `modules/voice.py` will attempt transcription (OpenAI Whisper → local Whisper → SpeechRecognition fallback) and then ask an LLM to generate a short answer/summary (if OpenAI client is configured).
## Configuration (env vars)
Add these to your `.env` as needed:
OPENAI_API_KEY=your_openai_api_key_here
# Optional overrides
OPEN_AI_KEY=your_openai_api_key_here   # fallback
SENTIMENT_MODEL=distilbert-base-uncased-finetuned-sst-2-english
ISKETCH_MODEL=runwayml/stable-diffusion-v1-5
ISKETCH_PROMPT=Apple-style minimalist product render...

## Security & Best Practices
* Never commit `.env` — the repo includes `.env.example`. Add `.env` to `.gitignore`.
* Use environment-managed secrets in production (Vault, AWS Secrets Manager, GitHub Actions secrets).
* For sensitive data, prefer local models or enterprise-managed APIs (avoid sending proprietary audio/text to third parties unless contractually allowed).
* Do not use `share=True` in `demo.launch()` when working with confidential data.

## Extensibility & Where to Customize

* Replace `isketch.generate_render` with your in-house diffusion pipeline or a higher-quality model.
* Integrate LangChain + a vectorstore in `app.py` for Retrieval-Augmented Generation (RAG) search over Apple docs.
* Add authentication to Gradio (e.g., `auth=("username", "password")` or use a reverse proxy with SSO).
* Swap the LLM model names in `modules/chatbot.py` and `modules/voice.py` to match your entitlements (GPT-4/4o/Claude/other).

## Troubleshooting
* Missing OpenAI key: Chatbot and Whisper features will warn and return a helpful message. Ensure `.env` is loaded.
* Slow iSketch: Image generation on CPU can be extremely slow. Prefer a GPU runtime and the correct torch/cuda versions.
* Transformers errors: If you get CUDA/torch version mismatches, uninstall and reinstall torch matching your CUDA or run CPU-only with `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
* SpeechRecognition errors: The Google fallback sends audio to Google — avoid for private audio.

## Tests & CI (suggested)
* Add `pytest` tests for each module:
  * Mock OpenAI responses (use `responses` or `unittest.mock`).
  * Use small static audio and text fixtures for voice/sentiment.
* Add GitHub Actions workflow:
  * Lint (flake8/black)
  * Unit tests
  * Build Docker image on merge
