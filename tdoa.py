"""
tdoa.py — Direction-of-arrival estimation using GCC-PHAT.

This is the REAL layer (not mocked). Given 4 synchronized mono audio
signals from a square 4-mic array, it estimates the time delay between
each mic pair using GCC-PHAT (Generalized Cross-Correlation with Phase
Transform), then converts those delays into an approximate arrival
angle.

Array geometry assumed (top-down view, mic spacing `d` meters):

        mic0 (front)
           |
mic3 ------+------ mic1
(left)     |      (right)
        mic2 (back)

This is the same geometry style used in the ESP32-S3 4-mic build.
Swap SPEED_OF_SOUND / MIC_SPACING_M / SAMPLE_RATE to match your real
hardware calibration.
"""

import numpy as np

SPEED_OF_SOUND = 343.0     # m/s at ~20°C
MIC_SPACING_M = 0.05       # 5cm between opposite mics — adjust to your build
SAMPLE_RATE = 16000        # match ESP32 mic sample rate


def gcc_phat(sig, ref_sig, fs=SAMPLE_RATE, max_tau=None, interp=16):
    """
    Estimate the time delay between `sig` and `ref_sig` using GCC-PHAT.
    Returns delay in seconds (positive = sig arrives after ref_sig).
    """
    n = sig.shape[0] + ref_sig.shape[0]
    n_fft = 1
    while n_fft < n:
        n_fft *= 2

    SIG = np.fft.rfft(sig, n=n_fft)
    REFSIG = np.fft.rfft(ref_sig, n=n_fft)
    R = SIG * np.conj(REFSIG)

    denom = np.abs(R)
    denom[denom < 1e-15] = 1e-15
    R /= denom  # phase transform

    cc = np.fft.irfft(R, n=interp * n_fft)
    max_shift = int(interp * n_fft / 2)
    if max_tau:
        max_shift = min(int(interp * fs * max_tau), max_shift)

    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    shift = np.argmax(np.abs(cc)) - max_shift
    tau = shift / float(interp * fs)
    return tau


def estimate_direction(mic_signals, fs=SAMPLE_RATE, mic_spacing=MIC_SPACING_M):
    """
    mic_signals: list of 4 numpy arrays [mic0_front, mic1_right, mic2_back, mic3_left]
    Returns dict with estimated angle (degrees, 0 = front, clockwise) and confidence.
    """
    max_tau = mic_spacing / SPEED_OF_SOUND

    ref = mic_signals[0]  # front mic as reference
    delays = []
    for i in range(1, 4):
        tau = gcc_phat(mic_signals[i], ref, fs=fs, max_tau=max_tau)
        delays.append(tau)

    # delays[0] = right vs front, delays[1] = back vs front, delays[2] = left vs front
    right_delay, back_delay, left_delay = delays

    # Simple planar estimate: use front/back axis and left/right axis
    # to build a 2D direction vector, then convert to an angle.
    x = (right_delay - left_delay)   # positive => sound arrives from the right
    y = (back_delay * -1)            # positive => sound arrives from the front

    angle_rad = np.arctan2(x, y)
    angle_deg = (np.degrees(angle_rad) + 360) % 360

    # Confidence heuristic: how large the delays are relative to max
    # possible delay (very small delays near noise floor => low confidence)
    max_possible = max_tau
    magnitude = np.mean([abs(d) for d in delays])
    confidence = float(min(1.0, magnitude / max_possible)) if max_possible > 0 else 0.0
    confidence = round(0.4 + 0.6 * confidence, 2)  # floor at 0.4 so it never reads as 0

    return {
        "angle_deg": round(float(angle_deg), 1),
        "label": _angle_to_label(angle_deg),
        "confidence": confidence,
        "raw_delays_ms": {
            "mic1_right": round(right_delay * 1000, 3),
            "mic2_back": round(back_delay * 1000, 3),
            "mic3_left": round(left_delay * 1000, 3),
        },
    }


def _angle_to_label(angle_deg):
    dirs = ["front", "front-right", "right", "back-right",
            "back", "back-left", "left", "front-left"]
    idx = int(((angle_deg + 22.5) % 360) / 45)
    return dirs[idx]
