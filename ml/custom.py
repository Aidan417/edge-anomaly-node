"""Train, evaluate and export the autoencoder on your own recordings.

    python -m ml.custom                     # uses data/custom/
    python -m ml.custom --epochs 300 --data data/custom

Expects WAV files recorded with tools/record_serial.py:

    data/custom/healthy/*.wav   the machine running normally (needed)
    data/custom/fault/*.wav     the same machine with a fault (optional, test only)

Same recipe as the CWRU pipeline: per-window normalisation, training on
healthy data only, each healthy file split in time 60/20/20 so overlapping
windows never leak, alarm threshold at the 99th percentile of healthy
validation scores. Writes everything the firmware needs to models/custom/:

    model_data.h      int8 model as a C array
    model_config.h    sample rate and alarm threshold
    report.json       sizes, threshold, and detection results if fault data exists

Build the firmware with "Use the model trained on your own recordings" on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.data import WINDOW, make_windows, normalise_windows

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "custom"
OUT = ROOT / "models" / "custom"
STRIDE = 64


def load_wavs(folder: Path) -> tuple[list[np.ndarray], int]:
    from scipy.io import wavfile

    signals, rate = [], None
    for f in sorted(folder.glob("*.wav")):
        sr, x = wavfile.read(f)
        if x.ndim > 1:
            x = x[:, 0]
        if rate is not None and sr != rate:
            raise ValueError(f"{f.name}: {sr} Hz, but earlier files are {rate} Hz")
        rate = sr
        signals.append(x.astype(np.float32))
    return signals, rate or 0


def split_healthy(signals: list[np.ndarray]):
    tr, va, te = [], [], []
    for x in signals:
        a, b = int(0.6 * len(x)), int(0.8 * len(x))
        for part, dst, stride in ((x[:a], tr, STRIDE), (x[a:b], va, WINDOW), (x[b:], te, WINDOW)):
            if len(part) >= WINDOW:
                dst.append(make_windows(part, WINDOW, stride))
    if not (tr and va and te):
        raise ValueError("not enough healthy audio: record at least a few seconds per file")
    return [normalise_windows(np.concatenate(p)) for p in (tr, va, te)]


def config_header(rate: int, threshold: float) -> str:
    return (
        "// Written by ml/custom.py for the model in models/custom/model_data.h.\n"
        "#pragma once\n\n"
        f"#define MODEL_SAMPLE_RATE_HZ {rate}\n"
        f"#define MODEL_THRESHOLD {threshold:.9g}f\n"
        '#define MODEL_NAME "custom autoencoder (int8)"\n'
        "#define MODEL_IS_CWRU 0\n"
    )


def main(data: Path = DATA, epochs: int = 300, seed: int = 0, out: Path = OUT) -> dict:
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.metrics import roc_auc_score

    from ml.export_tflite import convert, tflite_errors, to_c_header
    from ml.model import build_autoencoder

    healthy, rate = load_wavs(data / "healthy")
    if not healthy:
        raise SystemExit(f"no .wav files in {data / 'healthy'}")
    faults, fault_rate = load_wavs(data / "fault") if (data / "fault").is_dir() else ([], 0)
    if faults and fault_rate != rate:
        raise SystemExit(f"fault recordings are {fault_rate} Hz, healthy ones {rate} Hz")
    train, val, test_normal = split_healthy(healthy)
    test_fault = (normalise_windows(np.concatenate([make_windows(x, WINDOW, WINDOW) for x in faults]))
                  if faults else np.empty((0, WINDOW), np.float32))
    print(f"{rate} Hz | windows: train {len(train)}, val {len(val)}, "
          f"test healthy {len(test_normal)}, test fault {len(test_fault)}")

    tf.random.set_seed(seed)
    np.random.default_rng(seed).shuffle(train)
    model = build_autoencoder(WINDOW)
    model.fit(train[..., None], train[..., None], validation_data=(val[..., None], val[..., None]),
              epochs=epochs, batch_size=64, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])

    int8 = convert(model, train[:300])
    thr = float(np.percentile(tflite_errors(int8, val), 99))
    s_norm = tflite_errors(int8, test_normal)
    report = {"sample_rate_hz": rate, "params": int(model.count_params()), "int8_bytes": len(int8),
              "threshold": thr, "false_alarm_rate": float((s_norm > thr).mean()),
              "windows": {"train": len(train), "val": len(val),
                          "test_healthy": len(test_normal), "test_fault": len(test_fault)}}
    if len(test_fault):
        s_fault = tflite_errors(int8, test_fault)
        y = np.r_[np.zeros(len(s_norm)), np.ones(len(s_fault))]
        report["roc_auc"] = float(roc_auc_score(y, np.r_[s_norm, s_fault]))
        report["detection_rate"] = float((s_fault > thr).mean())

    out.mkdir(parents=True, exist_ok=True)
    (out / "autoencoder_int8.tflite").write_bytes(int8)
    (out / "model_data.h").write_text(to_c_header(int8))
    (out / "model_config.h").write_text(config_header(rate, thr))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    main(a.data, a.epochs, a.seed, a.out)
