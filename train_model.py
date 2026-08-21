"""
train_model.py — Train a real SonicSense sound classifier on ESC-50.

Classes:
  6 priority classes (mapped from ESC-50) + 1 "background" class
  (all other 44 ESC-50 categories).

Pipeline:
  WAV -> resample 16kHz -> log-mel spectrogram (64 mels) -> small CNN

Usage:
  1. Edit DATASET_DIR below to point at your ESC-50 folder. Expected layout:
       ESC-50/
         audio/            <- all 2000 .wav files
         meta/esc50.csv    <- the CSV you opened
     (If your csv/audio are elsewhere, just fix AUDIO_DIR and CSV_PATH.)
  2. pip install tensorflow librosa pandas scikit-learn
  3. python train_model.py

Outputs (into ./model/):
  sonicsense_cnn.keras   -> used by the new classifier.py
  labels.json            -> class index -> label mapping
  Also prints per-class accuracy on the held-out test fold.

Notes:
  - ESC-50 has 5 predefined folds. We train on folds 1-4, test on fold 5,
    which is the standard evaluation protocol.
  - Background is heavily class-weighted down / priority weighted up to
    counter the 1760-vs-240 imbalance.
  - Trains fine on CPU in roughly 10-20 min. If you have GPU-enabled
    TensorFlow it's faster, but not required.
"""

import os
import json
import numpy as np
import pandas as pd
import librosa
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

# ── Paths: EDIT THESE to match your machine ─────────────────────────────────
DATASET_DIR = os.environ.get("ESC50_DIR", "")   # <-- or set ESC50_DIR env var
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
CSV_PATH = os.path.join(DATASET_DIR, "meta", "esc50.csv")
OUT_DIR = "model"

# ── Audio / feature params (keep in sync with classifier.py) ────────────────
SAMPLE_RATE = 16000
CLIP_SECONDS = 5.0
N_MELS = 64
N_FFT = 1024
HOP = 512

# ── Class mapping ────────────────────────────────────────────────────────────
PRIORITY_MAP = {
    "siren": "Siren",
    "car_horn": "Car horn",
    "crying_baby": "Baby crying",
    "door_wood_knock": "Door knock",
    "glass_breaking": "Glass breaking",
    "clock_alarm": "Clock alarm",
}
BACKGROUND_LABEL = "Background"

LABELS = list(PRIORITY_MAP.values()) + [BACKGROUND_LABEL]  # 7 classes
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}


def wav_to_logmel(path):
    """Load a wav and convert to a fixed-size log-mel spectrogram."""
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=CLIP_SECONDS)
    target_len = int(SAMPLE_RATE * CLIP_SECONDS)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    # normalize to 0..1 per clip
    logmel = (logmel - logmel.min()) / (logmel.max() - logmel.min() + 1e-8)
    return logmel.astype(np.float32)  # shape (64, ~157)


def build_dataset():
    df = pd.read_csv(CSV_PATH)
    X, y, folds = [], [], []
    print(f"Loading {len(df)} clips... (this is the slow part, one-time)")
    for i, row in df.iterrows():
        path = os.path.join(AUDIO_DIR, row["C:\Users\User\Desktop\front-end\soft\sonicsense-backend\ESC-50-master\audio"])
        if not os.path.exists(path):
            continue
        label = PRIORITY_MAP.get(row["category"], BACKGROUND_LABEL)
        X.append(wav_to_logmel(path))
        y.append(LABEL_TO_IDX[label])
        folds.append(row["fold"])
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(df)}")
    X = np.array(X)[..., np.newaxis]  # (N, 64, T, 1)
    y = np.array(y)
    folds = np.array(folds)
    return X, y, folds


def build_model(input_shape, n_classes):
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    X, y, folds = build_dataset()
    print(f"Dataset: {X.shape}, labels: {np.bincount(y)}")

    # Standard ESC-50 protocol: folds 1-4 train, fold 5 test
    train_mask = folds != 5
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[~train_mask], y[~train_mask]

    # Counter the priority-vs-background imbalance
    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = dict(enumerate(weights))
    print("Class weights:", {LABELS[k]: round(v, 2) for k, v in class_weight.items()})

    model = build_model(X.shape[1:], len(LABELS))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=40,
        batch_size=32,
        class_weight=class_weight,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5),
        ],
    )

    # Per-class report on the test fold
    preds = model.predict(X_test).argmax(axis=1)
    print("\nPer-class accuracy (fold 5):")
    for idx, label in enumerate(LABELS):
        mask = y_test == idx
        if mask.sum() == 0:
            continue
        acc = (preds[mask] == idx).mean()
        print(f"  {label:<16} {acc * 100:5.1f}%  ({mask.sum()} clips)")

    model.save(os.path.join(OUT_DIR, "sonicsense_cnn.keras"))
    with open(os.path.join(OUT_DIR, "labels.json"), "w") as f:
        json.dump(LABELS, f)
    print(f"\nSaved model + labels to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
