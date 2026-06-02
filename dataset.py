#!/usr/bin/env python3
"""
Mel spectrogram dataset and preprocessing utilities.

Config C+: 128 mel bands, n_fft=1024, hop=128, duration=4.0s
Output shape: (3, 128, 501) — channels [mel_dB, delta, delta²]

Data layout expected:
  mel_cache_configC/train/<id>.npy
  mel_cache_configC/val/<id>.npy
  mel_cache_configC/test/<id>.npy
"""
from __future__ import annotations

import random
import warnings
from multiprocessing import Pool, cpu_count
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

KAGGLE = Path(__file__).resolve().parent.parent  # project/sehun/kaggle/

TRAIN_CSV      = KAGGLE / "train.csv"
VAL_CSV        = KAGGLE / "val.csv"
TEST_CSV         = KAGGLE / "test.csv"
TEST_LABELED_CSV = KAGGLE / "test_labeled.csv"
TRAIN_DIR      = KAGGLE.parent / "kaggle2" / "train"
VAL_DIR        = KAGGLE.parent / "kaggle2" / "val"
TEST_DIR       = KAGGLE.parent / "kaggle3" / "test"
CACHE_DIR      = KAGGLE / "mel_cache_configC"

LABELS = [
    "acoustic_brass", "acoustic_flute", "acoustic_guitar", "acoustic_keyboard",
    "acoustic_mallet", "acoustic_reed", "acoustic_string", "acoustic_vocal",
    "electronic_bass", "synthetic_vocal",
]
NUM_CLASSES = 10

SR         = 16000
DURATION   = 4.0
N_MELS     = 128
N_FFT      = 1024
HOP_LENGTH = 128
F_MIN      = 20
F_MAX      = 8000

NUM_WORKERS     = 8
TEST_BATCH_SIZE = 128
VAL_RATIO       = 0.10
LABEL_SMOOTHING = 0.05
WEIGHT_DECAY    = 1e-4


def _wav_ok(p: Path) -> bool:
    return p.is_file() and p.stat().st_size > 100


def _compute_mel_3ch(args: tuple) -> bool:
    wav_path, cache_path, n_samples = args
    cp = Path(cache_path)
    if cp.exists():
        return True
    try:
        y, _ = librosa.load(wav_path, sr=SR, mono=True)
        if len(y) < n_samples:
            y = np.pad(y, (0, n_samples - len(y)))
        y = y[:n_samples].astype(np.float32)
        mel = librosa.feature.melspectrogram(
            y=y, sr=SR, n_mels=N_MELS, n_fft=N_FFT,
            hop_length=HOP_LENGTH, fmin=F_MIN, fmax=F_MAX,
        )
        db = librosa.power_to_db(mel, ref=np.max)
        db = (db - db.mean()) / (db.std() + 1e-8)
        d1 = librosa.feature.delta(db)
        d2 = librosa.feature.delta(db, order=2)
        feat = np.stack([db, d1, d2], axis=0).astype(np.float32)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.save(cp, feat)
        return True
    except Exception as e:
        print(f"ERR {wav_path}: {e}")
        return False


def precompute_mel(dfs: list[pd.DataFrame]) -> None:
    n_samples = int(SR * DURATION)
    tasks = [(row["wav_path"], row["cache_path"], n_samples)
             for df in dfs for _, row in df.iterrows()]
    todo = [t for t in tasks if not Path(t[1]).exists()]
    print(f"Mel cache: {len(tasks)} total, {len(tasks)-len(todo)} cached, {len(todo)} todo")
    if not todo:
        return
    nw = min(max(1, cpu_count() - 2), 16)
    with Pool(nw) as pool:
        ok = sum(pool.map(_compute_mel_3ch, todo, chunksize=8))
    print(f"Cached {ok}/{len(todo)}")


def build_df(csv_path: Path, audio_dir: Path, cache_sub: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["file_name"].apply(lambda f: _wav_ok(audio_dir / f))].copy()
    cache_dir = CACHE_DIR / cache_sub
    df["wav_path"]   = df["file_name"].apply(lambda f: str(audio_dir / f))
    df["cache_path"] = df["file_name"].apply(
        lambda f: str(cache_dir / f.replace(".wav", ".npy"))
    )
    return df.reset_index(drop=True)


def build_test_df() -> pd.DataFrame:
    df = pd.read_csv(TEST_CSV)
    df = df[df["file_name"].apply(lambda f: _wav_ok(TEST_DIR / f))].copy()
    cache_dir = CACHE_DIR / "test"
    df["wav_path"]   = df["file_name"].apply(lambda f: str(TEST_DIR / f))
    df["cache_path"] = df["file_name"].apply(
        lambda f: str(cache_dir / f.replace(".wav", ".npy"))
    )
    return df.reset_index(drop=True)


def build_labeled_test_df() -> pd.DataFrame:
    df = pd.read_csv(TEST_LABELED_CSV)
    df = df[df["file_name"].apply(lambda f: _wav_ok(TEST_DIR / f))].copy()
    cache_dir = CACHE_DIR / "test"
    df["wav_path"]   = df["file_name"].apply(lambda f: str(TEST_DIR / f))
    df["cache_path"] = df["file_name"].apply(
        lambda f: str(cache_dir / f.replace(".wav", ".npy"))
    )
    return df.reset_index(drop=True)


def _filter_cached(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["cache_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)


class MelDataset(Dataset):
    def __init__(
        self, df, augment: bool = False,
        freq_mask: int = 16, time_mask: int = 40,
        num_freq_masks: int = 2, num_time_masks: int = 2,
        gain_prob: float = 0.5, gain_min: float = 0.7, gain_max: float = 1.3,
        noise_prob: float = 0.3, noise_std: float = 0.03,
    ):
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.gain_prob = gain_prob
        self.gain_min = gain_min
        self.gain_max = gain_max
        self.noise_prob = noise_prob
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        spec = np.load(row["cache_path"]).copy()  # (3, 128, T)
        if self.augment:
            if random.random() < self.gain_prob:
                spec *= random.uniform(self.gain_min, self.gain_max)
            if random.random() < self.noise_prob:
                spec += np.random.randn(*spec.shape).astype(np.float32) * self.noise_std
            _, fb, tb = spec.shape
            for _ in range(self.num_freq_masks):
                f = random.randint(0, self.freq_mask)
                f0 = random.randint(0, max(0, fb - f - 1))
                spec[:, f0:f0+f, :] = 0
            for _ in range(self.num_time_masks):
                t = random.randint(0, self.time_mask)
                t0 = random.randint(0, max(0, tb - t - 1))
                spec[:, :, t0:t0+t] = 0
        y = int(row["label_id"]) if "label_id" in row.index and pd.notna(row["label_id"]) else 0
        return torch.from_numpy(spec), y


def make_loader(ds: Dataset, shuffle: bool, batch: int = 64) -> DataLoader:
    kw = dict(
        batch_size=batch, shuffle=shuffle, num_workers=NUM_WORKERS,
        pin_memory=True, drop_last=shuffle and len(ds) > batch,
    )
    if NUM_WORKERS > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = 3
    return DataLoader(ds, **kw)


@torch.no_grad()
def predict_proba(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    import torch.nn.functional as F
    from torch.amp import autocast
    model.eval()
    probs = []
    for xb, _ in loader:
        xb = xb.to(device)
        with autocast("cuda", enabled=device.type == "cuda"):
            logits = model(xb)
        probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs)
