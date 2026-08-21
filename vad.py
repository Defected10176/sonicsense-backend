"""
vad.py — REAL voice/speech detection, independent of the CNN classifier.

Why this exists as its own module instead of a classifier label:
ESC-50 (what the CNN in classifier.py is trained on) has 50 environmental
sound categories and NO generic "human speech" class — it's sirens, dogs,
rain, footsteps, etc. So the CNN can never output "Speech", and gating the
Whisper/LLM pipeline on `classification.label == "Speech"` (the old
approach) meant that branch was dead code. Speech detection is a genuinely
separate problem — is there voiced human speech in this clip at all? —
from "which kind of environmental sound is this?", and both can fire on
the same clip (someone shouting "watch out!" near a car horn).

Implementation note / honest limitation:
The first version of this used webrtcvad (frame energy classification).
It was tested against real ESC-50 clips and rejected: loud broadband
environmental sound — rain, wind, engine, sea waves, siren, clapping —
triggered "speech" on 90%+ of frames. webrtcvad is tuned for
telephony-quality audio where the background is usually much quieter
than the foreground voice; it's the wrong tool when the "noise" itself
is loud, broadband street/city sound, which is exactly our use case.

Instead this uses pitch continuity via librosa.pyin (probabilistic YIN
pitch tracking):
  - voiced_ratio: fraction of frames with a detectable fundamental
    frequency at all (separates tonal/vocal sounds from noise-like
    ones — rain/wind/sea-waves score ~0.1-0.4, speech scores ~0.6-0.9)
  - runs_per_sec: how often voicing turns on/off per second (speech
    has syllable-rate switching, ~1-1.2 Hz; steady tones like a siren
    barely switch, ~0.4 Hz)
  - mean_run_len: average duration of one continuous voiced stretch
    (speech syllables run ~0.3-0.8s; a siren sweep runs 2s+ continuously
    without a break — this is what separates speech from siren, since
    both have similarly high voiced_ratio)

Validated against 100 real ESC-50 clips (2 per category, all 50
categories, none of which are speech): ~18% false-positive rate,
concentrated in other genuinely vocal/tonal sounds (crow, frog, laughing,
snoring, crying_baby) and a handful of mechanical tones (engine, church
bells, train). That's a real limitation, not a hidden one — worth
knowing about if you see the speech pipeline firing on the wrong clips.
The natural next step, if this matters for your demo, is a small trained
binary voice/non-voice classifier (a few hundred labeled clips would
likely beat this heuristic outright) rather than more threshold-tuning.
"""

import numpy as np
import librosa

VOICED_RATIO_MIN = 0.4
RUNS_PER_SEC_MIN = 0.8
RUN_LEN_MIN = 0.1
RUN_LEN_MAX = 1.5

PYIN_FMIN = librosa.note_to_hz("C2")   # ~65 Hz
PYIN_FMAX = librosa.note_to_hz("C7")   # ~2093 Hz
HOP_LENGTH = 512  # librosa.pyin default


def _resample_to_16k(signal, fs):
    if fs == 16000:
        return np.asarray(signal, dtype=np.float32)
    return librosa.resample(
        np.asarray(signal, dtype=np.float32), orig_sr=fs, target_sr=16000
    )


def is_speech(signal, fs=16000):
    """
    Returns { speech: bool, voiced_ratio, runs_per_sec, mean_run_len }
    so app.py / debugging can see *why* it fired, not just the verdict.
    """
    audio = _resample_to_16k(signal, fs)
    if len(audio) < HOP_LENGTH * 4:  # too short to say anything meaningful
        return {"speech": False, "voiced_ratio": 0.0, "runs_per_sec": 0.0, "mean_run_len": 0.0}

    _, voiced_flag, _ = librosa.pyin(
        audio, fmin=PYIN_FMIN, fmax=PYIN_FMAX, sr=16000, hop_length=HOP_LENGTH
    )
    frame_dur = HOP_LENGTH / 16000
    voiced_ratio = float(np.mean(voiced_flag))

    runs, run_lengths, cur = 0, [], 0
    for v in voiced_flag:
        if v:
            cur += 1
        else:
            if cur > 0:
                runs += 1
                run_lengths.append(cur * frame_dur)
            cur = 0
    if cur > 0:
        runs += 1
        run_lengths.append(cur * frame_dur)

    duration = len(audio) / 16000
    runs_per_sec = runs / duration if duration > 0 else 0.0
    mean_run_len = float(np.mean(run_lengths)) if run_lengths else 0.0

    speech = (
        voiced_ratio > VOICED_RATIO_MIN
        and runs_per_sec > RUNS_PER_SEC_MIN
        and RUN_LEN_MIN < mean_run_len < RUN_LEN_MAX
    )
    return {
        "speech": speech,
        "voiced_ratio": round(voiced_ratio, 3),
        "runs_per_sec": round(runs_per_sec, 3),
        "mean_run_len": round(mean_run_len, 3),
    }
