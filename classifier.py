"""
classifier.py — REAL trained CNN classifier (replaces the mock).

Drop-in replacement: same classify(signal, fs) API as the mock version,
so app.py needs zero changes. Loads the model trained by train_model.py
from ./model/.

Falls back to a clear error if the model files are missing (so you know
to run train_model.py first, instead of silently mocking).
"""

import os
import json
import numpy as np
import librosa
import tensorflow as tf

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "sonicsense_cnn.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")

# Must match train_model.py exactly
SAMPLE_RATE = 16000
CLIP_SECONDS = 5.0
N_MELS = 64
N_FFT = 1024
HOP = 512

# label -> alert type used by the frontend
TYPE_MAP = {
    "Siren": "danger",
    "Car horn": "danger",
    "Glass breaking": "danger",
    "Baby crying": "warning",
    "Door knock": "warning",
    "Clock alarm": "warning",
    "Background": "bg",
}

_model = None
_labels = None


def _load():
    global _model, _labels
    if _model is None:
        if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
            raise RuntimeError(
                "Trained model not found in ./model/. "
                "Run `python train_model.py` first (see its docstring for setup)."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        with open(LABELS_PATH) as f:
            _labels = json.load(f)
    return _model, _labels


def _to_logmel(signal, fs):
    """Same preprocessing as training: 16kHz, 5s pad/crop, 64-mel log spectrogram."""
    signal = np.asarray(signal, dtype=np.float32)
    if fs != SAMPLE_RATE:
        signal = librosa.resample(signal, orig_sr=fs, target_sr=SAMPLE_RATE)
    target_len = int(SAMPLE_RATE * CLIP_SECONDS)
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)))
    else:
        signal = signal[:target_len]
    mel = librosa.feature.melspectrogram(
        y=signal, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    logmel = (logmel - logmel.min()) / (logmel.max() - logmel.min() + 1e-8)
    return logmel.astype(np.float32)[np.newaxis, ..., np.newaxis]  # (1, 64, T, 1)


def classify(signal, fs=16000):
    """
    Real classification with the trained CNN.
    Returns the same shape of dict as the old mock:
      { label, type, confidence, mock: False, probs: {...} }
    """
    model, labels = _load()
    x = _to_logmel(signal, fs)
    probs = model.predict(x, verbose=0)[0]

    idx = int(np.argmax(probs))
    label = labels[idx]
    confidence = float(probs[idx])

    return {
        "label": label if label != "Background" else "Background noise",
        "type": TYPE_MAP.get(label, "bg"),
        "confidence": round(confidence, 2),
        "mock": False,
        "probs": {labels[i]: round(float(p), 3) for i, p in enumerate(probs)},
    }
