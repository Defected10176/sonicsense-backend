"""
speech.py — MOCK speech-to-text + LLM summarization layer.

Standing in for Whisper (transcription) + an LLM (summarization) so the
API contract is ready. When you're ready to wire up the real thing:
  - Swap `transcribe()` for a real Whisper call (openai-whisper,
    faster-whisper, or an API call).
  - Swap `summarize()` for a real LLM call (Anthropic/OpenAI API).

Only triggered when classifier.py returns label == "Speech".
"""

import random

MOCK_TRANSCRIPTS = [
    "Hey, watch out, car coming through!",
    "Can somebody help me over here?",
    "Excuse me, is anyone home?",
    "Watch your step, the floor's wet.",
]

MOCK_SUMMARIES = [
    "Someone nearby is giving a safety warning.",
    "A person is asking for assistance.",
    "Someone is trying to get your attention.",
    "A caution notice about the immediate surroundings.",
]


def transcribe(signal, fs=16000):
    """MOCK — replace with real Whisper inference."""
    return {
        "transcript": random.choice(MOCK_TRANSCRIPTS),
        "mock": True,
    }


def summarize(transcript):
    """MOCK — replace with real LLM call."""
    return {
        "summary": random.choice(MOCK_SUMMARIES),
        "mock": True,
    }
