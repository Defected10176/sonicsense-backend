# SonicSense Backend (local dev)

Flask API that powers the "Analyze" button on the SonicSense demo page.

## What's real vs mocked

| Layer | File | Status |
|---|---|---|
| Direction finding (TDOA) | `tdoa.py` | **Real** — GCC-PHAT cross-correlation on the 4 uploaded mic signals |
| Sound classification | `classifier.py` | **Mock** — real audio features (RMS/ZCR/spectral centroid) computed, but label picked with weighted randomness. Swap in a real TFLite Micro model later without touching `app.py`. |
| Speech understanding | `speech.py` | **Mock** — canned transcript + summary, only triggered when classifier picks "Speech". Swap in real Whisper + LLM calls later. |

## Setup

```bash
cd sonicsense-backend
pip install -r requirements.txt --break-system-packages   # or use a venv
python app.py
```

Server runs at `http://localhost:5000`.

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
    "classification": { "label": "Siren", "type": "danger", "confidence": 0.91, "mock": true },
    "direction": { "angle_deg": 45.0, "label": "front-right", "confidence": 0.78 },
    "speech": null
  }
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
