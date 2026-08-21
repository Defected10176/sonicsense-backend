"""
test_backend.py — quick console test for the SonicSense backend.

Generates synthetic 4-mic WAV files (no ESC-50 needed) and POSTs them
to your locally running server, printing the response.

Usage:
    python test_backend.py

Requires: pip install numpy scipy requests
"""

import numpy as np
from scipy.io import wavfile
import requests
import json

FS = 16000
URL = "http://localhost:5000/api/analyze"


def make_4mic(base_signal, delay_samples, prefix):
    """Fake a 4-mic array by delaying copies of the same signal, like a
    sound arriving slightly later at different mics."""
    mic1 = base_signal
    mic2 = np.roll(base_signal, delay_samples)
    mic3 = np.roll(base_signal, delay_samples * 2)
    mic4 = np.roll(base_signal, -delay_samples)
    paths = []
    for name, sig in zip(["mic1", "mic2", "mic3", "mic4"], [mic1, mic2, mic3, mic4]):
        path = f"{prefix}_{name}.wav"
        wavfile.write(path, FS, (sig * 32767).astype(np.int16))
        paths.append(path)
    return paths


def post_and_print(label, paths):
    print(f"\n=== {label} ===")
    files = {}
    handles = []
    for name, path in zip(["mic1", "mic2", "mic3", "mic4"], paths):
        f = open(path, "rb")
        handles.append(f)
        files[name] = f
    try:
        r = requests.post(URL, files=files)
    finally:
        for f in handles:
            f.close()
    print(f"HTTP {r.status_code}")
    print(json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    # 1. Health check
    print("=== Health check ===")
    print(requests.get("http://localhost:5000/api/health").json())

    # 2. Siren-like tone (a rising/falling frequency sweep, roughly siren-shaped)
    t = np.linspace(0, 3, FS * 3)
    siren = np.sin(2 * np.pi * (700 + 300 * np.sin(2 * np.pi * 0.7 * t)) * t) * 0.4
    post_and_print("Siren-like tone", make_4mic(siren, delay_samples=8, prefix="test_siren"))

    # 3. Plain noise (should classify as Background, no speech)
    noise = np.random.randn(FS * 3) * 0.05
    post_and_print("Background noise", make_4mic(noise, delay_samples=8, prefix="test_noise"))

    print("\nDone. For a real speech test, record yourself saying a sentence,")
    print("resample it to 16kHz mono WAV, and pass its path into make_4mic().")