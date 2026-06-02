#!/usr/bin/env python3
"""
Final inference: test.csv → submission.csv

Pipeline:
  1. Ensemble    : s53×0.450 + s63×0.275 + MixUp_s42×0.275
  2. Calibration : log-prob bias (val set grid search)
                   mallet=-2.0  guitar=-1.0
  3. Heuristics  : acoustic feature-based post-correction for keyboard domain shift
                   (staccato-style keyboard in test misclassified as guitar/mallet)

     Guitar→keyboard : delta_std > 0.051
       (keyboard training p90=0.044, p95=0.058 — staccato outliers exceed this)

     Mallet→keyboard : hi_energy < -0.15  AND  lo_energy > 0.40  AND  delta_std < 0.07
       (val distribution midpoints: keyboard lo=0.504/hi=-0.441 vs mallet lo=0.324/hi=-0.189;
        delta_std < 0.07 excludes true mallet which clusters at mean=0.062)

Usage:
  python3 predict.py
  → writes submission.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

KB_IDX, MALLET_IDX, GUITAR_IDX = 3, 4, 2

HERE   = Path(__file__).resolve().parent
KAGGLE = HERE.parent

# Ensemble weights tuned on internal val split (see metrics/val_summary.json)
ENS_WEIGHTS = {
    HERE / "probs" / "widecnn_s53_probs.npy": 0.450,
    HERE / "probs" / "widecnn_s63_probs.npy": 0.275,
    HERE / "probs" / "mixup_s42_probs.npy":   0.275,
}

MALLET_BIAS = -2.000   # val grid search
GUITAR_BIAS = -1.000

G_DSTD_THRESH = 0.055  # guitar→keyboard: keyboard training p95=0.058 반올림
M_HI_THRESH   = -0.250 # mallet→keyboard: keyboard hi(-0.441) vs mallet hi(-0.189) 중간 보수적
M_LO_THRESH   =  0.350 # mallet→keyboard: mallet lo_energy mean(0.324) 바로 위
M_DSTD_THRESH =  0.075 # mallet→keyboard: mallet delta_std mean(0.062) + ~1std


def load_ensemble():
    ens = None
    for path, w in ENS_WEIGHTS.items():
        p = np.load(path)
        ens = w * p if ens is None else ens + w * p
    return ens


def calibrate(probs):
    log_p = np.log(probs + 1e-9)
    log_p[:, MALLET_IDX] += MALLET_BIAS
    log_p[:, GUITAR_IDX] += GUITAR_BIAS
    exp_p = np.exp(log_p - log_p.max(1, keepdims=True))
    return exp_p / exp_p.sum(1, keepdims=True)


def load_features(ids):
    dstd = np.zeros(len(ids))
    lo   = np.zeros(len(ids))
    hi   = np.zeros(len(ids))
    for i, tid in enumerate(ids):
        fp = KAGGLE / "mel_cache_configC" / "test" / f"{tid}.npy"
        if not fp.exists():
            continue
        mel      = np.load(fp)
        dstd[i]  = float(mel[1].std())
        lo[i]    = float(mel[0][:32].mean())
        hi[i]    = float(mel[0][96:].mean())
    return dstd, lo, hi


def main():
    test = pd.read_csv(KAGGLE / "test.csv")
    ids  = test["id"].values

    print("Loading ensemble ...")
    ens  = load_ensemble()
    cal  = calibrate(ens)
    pred = cal.argmax(1).copy()

    print("Loading acoustic features ...")
    dstd, lo, hi = load_features(ids)

    # guitar → keyboard
    g2k = (pred == GUITAR_IDX) & (dstd > G_DSTD_THRESH)
    pred[g2k] = KB_IDX
    print(f"  guitar→keyboard : {g2k.sum()}")

    # mallet → keyboard
    m2k = (pred == MALLET_IDX) & (hi < M_HI_THRESH) & (lo > M_LO_THRESH) & (dstd < M_DSTD_THRESH)
    pred[m2k] = KB_IDX
    print(f"  mallet→keyboard : {m2k.sum()}")

    out = HERE / "submission.csv"
    pd.DataFrame({"id": test["id"], "label_id": pred}).to_csv(out, index=False)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
