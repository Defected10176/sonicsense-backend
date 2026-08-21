"""
speech.py — REAL speech-to-text + LLM summarization layer.

  transcribe() -> openai-whisper, running locally (no network calls
                  after the model weights are cached on first run).
  summarize()  -> Gemini API by default (free tier, no credit card —
                  google.generativeai gemini-2.5-flash), or Anthropic
                  if you set LLM_PROVIDER=anthropic and have credits.

Triggered by vad.py detecting human speech (NOT by the CNN classifier —
ESC-50 has no generic "speech" class, so that's a separate signal).

Setup (Gemini, default — free, no credit card):
  pip install openai-whisper google-genai
  export GEMINI_API_KEY=...   # get one at aistudio.google.com/apikey

Setup (Anthropic, optional — pay-as-you-go, ~$5 free trial credit on
new accounts, no credit card needed for the trial):
  pip install openai-whisper anthropic
  export LLM_PROVIDER=anthropic
  export ANTHROPIC_API_KEY=sk-ant-...   # console.anthropic.com

First call to transcribe() downloads the Whisper "base" model (~140MB)
and caches it in ~/.cache/whisper — needs internet once, then works
offline. Swap WHISPER_MODEL_SIZE below for "tiny" if you want something
lighter for an ESP32-adjacent dev loop, or "small"/"medium" for accuracy.
"""

import os
import numpy as np
import whisper

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "base")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")  # "gemini" or "anthropic"
GEMINI_MODEL = "gemini-2.5-flash"
ANTHROPIC_MODEL = "claude-sonnet-4-6"

_whisper_model = None
_gemini_client = None
_anthropic_client = None

SUMMARY_PROMPT = (
    "You are the speech-understanding layer of SonicSense, a wearable "
    "for visually impaired users. Summarize the following transcribed "
    "speech in ONE short, plain sentence — only what the user needs to "
    "know right now (who's talking, what they want, any warning). "
    "No preamble, no quotes, just the sentence.\n\n"
    'Transcript: "{transcript}"'
)


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
    return _whisper_model


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Get a free key (no credit card) at "
                "https://aistudio.google.com/apikey and "
                "`export GEMINI_API_KEY=...` before starting the server."
            )
        from google import genai
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Get a key from "
                "https://console.anthropic.com and `export ANTHROPIC_API_KEY=...` "
                "before starting the server."
            )
        from anthropic import Anthropic
        _anthropic_client = Anthropic(api_key=api_key)
    return _anthropic_client


def transcribe(signal, fs=16000):
    """
    Real Whisper transcription.
    `signal` is a float64/float32 mono array from app.py's read_wav_from_upload.
    Whisper wants float32 at 16kHz in roughly [-1, 1].
    """
    audio = np.asarray(signal, dtype=np.float32)
    if fs != 16000:
        # whisper.load_audio resamples from files; for in-memory arrays we
        # do a simple resample so we don't need to round-trip through disk.
        import librosa
        audio = librosa.resample(audio, orig_sr=fs, target_sr=16000)

    model = _get_whisper_model()
    result = model.transcribe(audio, fp16=False, language=None)
    return {
        "transcript": result["text"].strip(),
        "language": result.get("language"),
        "mock": False,
    }


def _summarize_gemini(transcript):
    client = _get_gemini_client()
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=SUMMARY_PROMPT.format(transcript=transcript),
    )
    return response.text.strip()


def _summarize_anthropic(transcript):
    client = _get_anthropic_client()
    message = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=60,
        messages=[{"role": "user", "content": SUMMARY_PROMPT.format(transcript=transcript)}],
    )
    return "".join(
        block.text for block in message.content if block.type == "text"
    ).strip()


def summarize(transcript):
    """Real LLM summarization. Provider picked by LLM_PROVIDER env var."""
    if not transcript:
        return {"summary": "", "mock": False}

    if LLM_PROVIDER == "anthropic":
        summary = _summarize_anthropic(transcript)
    else:
        summary = _summarize_gemini(transcript)

    return {"summary": summary, "mock": False}
