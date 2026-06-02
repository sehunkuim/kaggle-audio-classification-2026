#!/usr/bin/env python3
"""
Precompute 3-channel mel spectrogram caches for all splits.

Config C+: 128 mel bands, n_fft=1024, hop=128, 4.0s → (3, 128, 501)
Channels: [mel_dB (z-scored), delta, delta²]
Cached as .npy in mel_cache_configC/{train,val,test}/

Must be run before any training script. Idempotent — skips already-cached files.

Usage:
  python3 precompute_mel.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset import (
    TRAIN_CSV, VAL_CSV, TRAIN_DIR, VAL_DIR,
    build_df, build_test_df, precompute_mel,
)

if __name__ == "__main__":
    tr_df = build_df(TRAIN_CSV, TRAIN_DIR, "train")
    va_df = build_df(VAL_CSV, VAL_DIR, "val")
    te_df = build_test_df()
    precompute_mel([tr_df, va_df, te_df])
    print("Done.")
