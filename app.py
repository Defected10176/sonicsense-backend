"""
app.py — SonicSense backend (local dev).

Endpoint: POST /api/analyze
  Form-data fields (all required, mono WAV, same sample rate/length):
    mic1  -> front mic
    mic2  -> right mic
    mic3  -> back mic
    mic4  -> left mic

Returns JSON:
{
  "classification": { "label": str, "type": str, "confidence": float, ... },
  "direction": { "angle_deg": float, "label": str, "confidence": float, ... },
  "speech": null | { "transcript": str, "summary": str, "mock": true }
}

Run:
  pip install -r requirements.txt
  python app.py
  -> listens on http://localhost:5000
"""

import io
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from scipy.io import wavfile

from tdoa import estimate_direction
from classifier import classify
from vad import is_speech
from speech import transcribe, summarize

app = Flask(__name__)
CORS(app)  # allow the Next.js dev server (localhost:3000) to call this


def read_wav_from_upload(file_storage):
    """Read an uploaded WAV file into a mono float64 numpy array."""
    data = file_storage.read()
    fs, signal = wavfile.read(io.BytesIO(data))

    if signal.ndim > 1:
        signal = signal.mean(axis=1)  # collapse to mono if needed

    if np.issubdtype(signal.dtype, np.integer):
        max_val = np.iinfo(signal.dtype).max
        signal = signal.astype(np.float64) / max_val
    else:
        signal = signal.astype(np.float64)

    return fs, signal


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/analyze", methods=["POST"])
def analyze():
    required = ["mic1", "mic2", "mic3", "mic4"]
    missing = [f for f in required if f not in request.files]
    if missing:
        return jsonify({
            "error": f"Missing required file field(s): {', '.join(missing)}. "
                     f"Upload 4 mono WAV files as mic1, mic2, mic3, mic4."
        }), 400

    try:
        signals = []
        fs = None
        for f in required:
            file_fs, sig = read_wav_from_upload(request.files[f])
            fs = file_fs
            signals.append(sig)

        # Trim to the shortest signal so all 4 line up
        min_len = min(len(s) for s in signals)
        if min_len == 0:
            return jsonify({"error": "One or more uploaded files contained no audio."}), 400
        signals = [s[:min_len] for s in signals]

        # 1. Direction finding (real GCC-PHAT)
        direction = estimate_direction(signals, fs=fs)

        # 2. Sound classification (real CNN, trained on ESC-50)
        result = classify(signals[0], fs=fs)  # use front mic as the reference channel

        # 3. Speech understanding (real Whisper + Claude), gated on real VAD —
        # NOT on the classifier label. ESC-50 has no "speech" class, so the
        # CNN can never say "Speech"; voice activity is a separate signal
        # that can co-occur with any classified sound (e.g. someone shouting
        # near a car horn).
        speech = None
        voice = is_speech(signals[0], fs=fs)
        if voice["speech"]:
            try:
                t = transcribe(signals[0], fs=fs)
                if t["transcript"]:
                    s = summarize(t["transcript"])
                    speech = {
                        "transcript": t["transcript"],
                        "summary": s["summary"],
                        "mock": False,
                    }
            except Exception as e:
                # e.g. ANTHROPIC_API_KEY missing, Whisper model not yet
                # downloaded/cached, no network — don't fail the whole
                # request just because the speech step isn't available.
                # Classification + direction are still good; only the
                # speech field degrades.
                speech = {"error": str(e), "mock": False}

        return jsonify({
            "classification": result,
            "direction": direction,
            "speech": speech,
        })

    except Exception as e:
        return jsonify({"error": f"Failed to process audio: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
