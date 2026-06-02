#!/usr/bin/env python3
"""
Post-hoc log-probability bias calibration using the internal validation split.

The ensemble systematically overestimates mallet and guitar confidence.
We correct this by adding fixed biases to the log-probabilities and
searching for the values that maximize validation macro F1.

Run this after training to derive MALLET_BIAS and GUITAR_BIAS for predict.py.
Val probs must be saved from the training loop (pass --save-val-probs flag).

Usage:
  python3 calibrate_val.py --val-probs path/to/val_probs.npy --val-labels path/to/val_labels.npy
"""
import argparse

import numpy as np
from sklearn.metrics import f1_score

LABELS = [
    "acoustic_brass", "acoustic_flute", "acoustic_guitar", "acoustic_keyboard",
    "acoustic_mallet", "acoustic_reed", "acoustic_string", "acoustic_vocal",
    "electronic_bass", "synthetic_vocal",
]
MALLET_IDX, GUITAR_IDX = 4, 2


def calibrate(probs, mallet_bias, guitar_bias):
    log_p = np.log(probs + 1e-9)
    log_p[:, MALLET_IDX] += mallet_bias
    log_p[:, GUITAR_IDX] += guitar_bias
    exp_p = np.exp(log_p - log_p.max(1, keepdims=True))
    return exp_p / exp_p.sum(1, keepdims=True)


def grid_search(probs, labels):
    best_f1, best_mb, best_gb = 0.0, 0.0, 0.0
    for mb in np.arange(-4.0, 0.5, 0.125):
        for gb in np.arange(-1.0, 1.0, 0.125):
            cal  = calibrate(probs, mb, gb)
            pred = cal.argmax(1)
            f1   = f1_score(labels, pred, average="macro")
            if f1 > best_f1:
                best_f1, best_mb, best_gb = f1, mb, gb
    return best_mb, best_gb, best_f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val-probs",  required=True)
    p.add_argument("--val-labels", required=True)
    args = p.parse_args()

    probs  = np.load(args.val_probs)
    labels = np.load(args.val_labels)

    raw_f1 = f1_score(labels, probs.argmax(1), average="macro")
    print(f"Raw val macro F1: {raw_f1:.4f}")

    mb, gb, cal_f1 = grid_search(probs, labels)
    print(f"Best calibration: mallet_bias={mb:.3f}  guitar_bias={gb:.3f}  val_f1={cal_f1:.4f}")
    print(f"\nPaste into predict.py:")
    print(f"  MALLET_BIAS = {mb:.3f}")
    print(f"  GUITAR_BIAS = {gb:.3f}")


if __name__ == "__main__":
    main()
