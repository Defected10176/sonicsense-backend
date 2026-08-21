# SonicSense Backend (local dev)

Flask API that powers the "Analyze" button on the SonicSense demo page.

## What's real

| Layer | File | Status |
|---|---|---|
| Direction finding (TDOA) | `tdoa.py` | **Real** — GCC-PHAT cross-correlation on the 4 uploaded mic signals |
| Sound classification | `classifier.py` | **Real** — CNN trained on ESC-50 (`train_model.py`), loaded from `model/`. See accuracy caveats below. |
| Speech detection | `vad.py` | **Real** — pitch-continuity heuristic (librosa.pyin), independent of the classifier. See "Why speech detection is separate" below. |
| Speech-to-text | `speech.py` (`transcribe`) | **Real** — openai-whisper, runs locally |
| Speech summarization | `speech.py` (`summarize`) | **Real** — Gemini API by default (free, no credit card), or Anthropic if you set `LLM_PROVIDER=anthropic` |

## Setup

```bash
cd sonicsense-backend
pip install -r requirements.txt --break-system-packages   # or use a venv
export GEMINI_API_KEY=...   # free, no credit card: aistudio.google.com/apikey
python app.py
```

Server runs at `http://localhost:5000`.

The first request that triggers speech understanding downloads the Whisper
"base" model (~140MB) to `~/.cache/whisper` — needs internet once, then
works offline. If you want something lighter for a faster dev loop, set
`WHISPER_MODEL_SIZE=tiny` before starting the server.

Without `GEMINI_API_KEY` set, classification and direction still work
fine — the `speech` field in the response comes back as
`{"error": "GEMINI_API_KEY is not set...", "mock": false}` instead of
a transcript/summary, rather than failing the whole request.

**If you'd rather use Anthropic** (better quality, but pay-as-you-go —
new accounts get ~$5 free trial credit, no card needed, which covers a lot
of demo runs since each summary call is tiny):
```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-ant-...   # console.anthropic.com
```

## Retraining the classifier

`model/sonicsense_cnn.keras` is already trained and committed, so you don't
need to do this to run the server. If you want to retrain (more data, more
epochs, different classes):

```bash
git clone https://github.com/karolpiczak/ESC-50.git
export ESC50_DIR=/path/to/ESC-50
pip install pandas scikit-learn --break-system-packages
python train_model.py
```

Takes ~5-10 min on CPU. Trains on ESC-50 folds 1-4, evaluates on fold 5
(standard ESC-50 protocol), prints per-class accuracy, saves to `model/`.

**Current accuracy (fold 5, 8 test clips per class):**

| Class | Accuracy |
|---|---|
| Siren | 87.5% |
| Baby crying | 87.5% |
| Door knock | 87.5% |
| Background | 73.6% |
| Glass breaking | 50.0% |
| Clock alarm | 37.5% |
| Car horn | 12.5% |

Car horn and clock alarm are weak — ESC-50 only has 40 clips per class
(32 for training after the fold split), which isn't a lot for a class that
covers a wide range of real-world horn sounds. If car horn detection
matters for your demo, the fastest fix is more labeled data for that class
specifically, not more epochs on what's here.

## Why speech detection is separate from sound classification

ESC-50 (what the CNN is trained on) has 50 environmental sound categories
and no generic "human speech" class. Early on, the code gated Whisper on
`classification.label == "Speech"` — that could never fire, so the whole
speech pipeline was dead. `vad.py` fixes this by asking a different
question ("is there voiced human speech in this clip at all?") using pitch
continuity instead of the CNN's sound-type classification. Both can fire
on the same clip — e.g. someone shouting "watch out!" near a car horn.

This was tested against all 50 ESC-50 categories (100 clips) to check the
false-positive rate: ~18%, concentrated in other genuinely vocal/tonal
sounds (crow, frog, snoring, crying baby) and a few mechanical tones
(engine, church bells, train). That's a real limitation — worth knowing
about if the speech pipeline fires when you don't expect it. See the
docstring in `vad.py` for the full reasoning, including why a
straightforward energy-based VAD (webrtcvad) was tried first and rejected
(it flagged rain/wind/siren as speech 90%+ of the time — wrong tool for
loud broadband street noise).

## Endpoints

- `GET /api/health` — sanity check, returns `{"status": "ok"}`
- `POST /api/analyze` — form-data with 4 mono WAV files:
  - `mic1` = front mic
  - `mic2` = right mic
  - `mic3` = back mic
  - `mic4` = left mic

  All 4 files should be the same length/sample rate (captured simultaneously).
  Returns:
  ```json
  {
    "classification": {
      "label": "Siren", "type": "danger", "confidence": 0.42, "mock": false,
      "probs": { "Siren": 0.42, "Car horn": 0.10, "...": "..." }
    },
    "direction": { "angle_deg": 121.2, "label": "back-right", "confidence": 0.93 },
    "speech": null
  }
  ```
  `speech` is non-null only when `vad.py` detects voiced speech in the
  front-mic signal, regardless of what `classification` says:
  ```json
  "speech": { "transcript": "...", "summary": "...", "mock": false }
  ```
  or, if Whisper/Anthropic aren't available:
  ```json
  "speech": { "error": "...", "mock": false }
  ```

## Testing without real hardware recordings

You can generate 4 synthetic WAV files with a known time delay between them
to sanity-check the TDOA math:

```python
import numpy as np
from scipy.io import wavfile

fs = 16000
t = np.linspace(0, 1, fs)
base = np.sin(2*np.pi*2500*t) * 0.3 + np.random.randn(fs) * 0.02
delay = 5  # samples

mic1 = base
mic2 = np.roll(base, delay)      # sound arrives slightly later on the right
mic3 = np.roll(base, delay * 2)  # even later on the back mic
mic4 = np.roll(base, -delay)     # arrives earlier on the left (sound from the right side)

for name, sig in zip(["mic1", "mic2", "mic3", "mic4"], [mic1, mic2, mic3, mic4]):
    wavfile.write(f"{name}.wav", fs, (sig * 32767).astype(np.int16))
```

For a real end-to-end test (classification + direction + speech), take any
ESC-50 clip or a short recorded/synthesized sentence, resample to 16kHz
mono, and duplicate it 4 ways with small `np.roll` offsets the same way.

## Adjusting for your real hardware

Edit the constants at the top of `tdoa.py`:
- `MIC_SPACING_M` — actual distance between opposite mics on your ESP32-S3 array
- `SAMPLE_RATE` — should match what the ESP32 actually samples at

## Connecting the frontend

The Next.js frontend (`sonicsense-next`) expects this backend at
`http://localhost:5000` by default. To point it elsewhere, set an env var
in the frontend project:

```
NEXT_PUBLIC_API_URL=http://localhost:5000
```

CORS is already enabled (`flask-cors`) so the Next.js dev server on
`localhost:3000` can call this API directly.
