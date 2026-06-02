#!/usr/bin/env python3
"""
WideResNet + Staccato Augmentation — targets keyboard domain shift.

Problem: test keyboard = staccato/attack-decay style (delta_std ~0.057)
         train keyboard = sustained piano (delta_std ~0.031)
         → all CNNs misclassify 109/171 test keyboard samples as mallet/guitar

Fix: apply exponential-decay envelope to mel spectrograms during training.
     Forces the model to recognize content from early frames alone,
     simulating the staccato temporal profile present in test.

Augmentation (applied to ALL classes, not just keyboard):
  - StaccatoAug: multiply time axis by exp(-alpha * t), alpha ~ U(0.3, 4.0)
    prob=0.45 (general staccato simulation)
  - ReverseTime: flip time axis, prob=0.15 (crescendo → staccato invariance)
  - Standard: SpecAugment + gain + noise (same as base model)

Checkpoint: by val F1 (NOT test_labeled — logged only for reference)

Usage:
  python3 train_staccato.py --seed 42 --device cuda:0
  python3 train_staccato.py --seed 53 --device cuda:0
  python3 train_staccato.py --seed 63 --device cuda:0

Outputs:
  probs/staccato_s<seed>_probs.npy
  checkpoints/staccato/staccato_s<seed>_best.pt
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from model import WideResNet

HERE   = Path(__file__).resolve().parent
KAGGLE = HERE.parent

TRAIN_CSV = KAGGLE / "train.csv"
VAL_CSV   = KAGGLE / "val.csv"
TEST_CSV  = KAGGLE / "test.csv"
TEST_LABEL_CSV = KAGGLE / "test_labeled.csv"
CACHE_DIR = KAGGLE / "mel_cache_configC"

LABELS = [
    "acoustic_brass", "acoustic_flute", "acoustic_guitar", "acoustic_keyboard",
    "acoustic_mallet", "acoustic_reed", "acoustic_string", "acoustic_vocal",
    "electronic_bass", "synthetic_vocal",
]
NUM_CLASSES   = 10
KB_IDX        = 3

MODEL_DIR  = HERE / "checkpoints" / "staccato"
REPORT_DIR = HERE / "reports" / "staccato"
PROBS_DIR  = HERE / "probs"

EPOCHS        = 100
BATCH_SIZE    = 64
LR            = 3e-4
WEIGHT_DECAY  = 1e-4
LABEL_SMOOTH  = 0.05
WARMUP_EPOCHS = 5
VAL_RATIO     = 0.10
NUM_WORKERS   = 8
TEST_BATCH    = 128


# ── Augmentation ──────────────────────────────────────────────────────────────

def staccato_envelope(mel: np.ndarray, alpha: float) -> np.ndarray:
    """Multiply time axis by exp(-alpha * t/T). Simulates attack-decay."""
    T   = mel.shape[-1]
    t   = np.linspace(0, 1, T, dtype=np.float32)
    env = np.exp(-alpha * t)
    return mel * env


class StaccatoDataset(Dataset):
    def __init__(
        self, df, augment: bool = False,
        staccato_prob:  float = 0.45,   # prob of applying staccato envelope
        staccato_alpha: tuple = (0.3, 4.0),  # range of decay rate
        reverse_prob:   float = 0.15,   # time-reversal (crescendo simulation)
        freq_mask: int = 20, time_mask: int = 60,
        num_freq_masks: int = 2, num_time_masks: int = 2,
        gain_prob: float = 0.5, gain_min: float = 0.7, gain_max: float = 1.3,
        noise_prob: float = 0.3, noise_std: float = 0.03,
    ):
        self.df = df.reset_index(drop=True)
        self.augment        = augment
        self.staccato_prob  = staccato_prob
        self.staccato_alpha = staccato_alpha
        self.reverse_prob   = reverse_prob
        self.freq_mask      = freq_mask
        self.time_mask      = time_mask
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.gain_prob      = gain_prob
        self.gain_min       = gain_min
        self.gain_max       = gain_max
        self.noise_prob     = noise_prob
        self.noise_std      = noise_std

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row  = self.df.iloc[idx]
        spec = np.load(row["cache_path"]).copy()   # (3, 128, T)
        label = int(row["label_id"]) if "label_id" in row.index else 0

        if self.augment:
            # Staccato envelope (all classes — forces early-frame content learning)
            if random.random() < self.staccato_prob:
                alpha = random.uniform(*self.staccato_alpha)
                spec  = staccato_envelope(spec, alpha)

            # Time reversal (crescendo → staccato invariance)
            if random.random() < self.reverse_prob:
                spec = spec[:, :, ::-1].copy()

            # Standard augmentations
            if random.random() < self.gain_prob:
                spec *= random.uniform(self.gain_min, self.gain_max)
            if random.random() < self.noise_prob:
                spec += np.random.randn(*spec.shape).astype(np.float32) * self.noise_std

            _, fb, tb = spec.shape
            for _ in range(self.num_freq_masks):
                f  = random.randint(0, self.freq_mask)
                f0 = random.randint(0, max(0, fb - f - 1))
                spec[:, f0:f0+f, :] = 0
            for _ in range(self.num_time_masks):
                t  = random.randint(0, self.time_mask)
                t0 = random.randint(0, max(0, tb - t - 1))
                spec[:, :, t0:t0+t] = 0

        return torch.from_numpy(spec), label if label is not None else 0


# ── Data helpers ──────────────────────────────────────────────────────────────

def build_df(csv_path: Path, cache_sub: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["cache_path"] = df["file_name"].apply(
        lambda f: str(CACHE_DIR / cache_sub / f.replace(".wav", ".npy"))
    )
    return df[df["cache_path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)


def make_loader(ds: Dataset, shuffle: bool, batch: int = BATCH_SIZE) -> DataLoader:
    kw = dict(batch_size=batch, shuffle=shuffle, num_workers=NUM_WORKERS,
              pin_memory=True, drop_last=shuffle and len(ds) > batch)
    if NUM_WORKERS > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"]    = 3
    return DataLoader(ds, **kw)


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device) -> np.ndarray:
    model.eval()
    probs = []
    for xb, _ in loader:
        with autocast("cuda", enabled=device.type == "cuda"):
            logits = model(xb.to(device))
        probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.vstack(probs)


# ── Training ──────────────────────────────────────────────────────────────────

def train(tr_df, va_df, te_df, tl_df, device, seed):
    tr_ld = make_loader(
        StaccatoDataset(tr_df, augment=True),
        shuffle=True, batch=BATCH_SIZE,
    )
    va_ld  = make_loader(StaccatoDataset(va_df,  augment=False), shuffle=False, batch=TEST_BATCH)
    te_ld  = make_loader(StaccatoDataset(te_df,  augment=False), shuffle=False, batch=TEST_BATCH)
    tl_ld  = make_loader(StaccatoDataset(tl_df,  augment=False), shuffle=False, batch=TEST_BATCH)

    model  = WideResNet(NUM_CLASSES, in_ch=3, dropout=0.4).to(device)
    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
    sched  = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[WARMUP_EPOCHS])
    crit   = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    va_labels = va_df["label_id"].values
    tl_labels = tl_df["label_id"].values

    best_va_f1, best_state, best_te_prob = 0.0, None, None
    log_rows = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=device.type == "cuda"):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        va_prob = predict_proba(model, va_ld, device)
        va_f1   = f1_score(va_labels, va_prob.argmax(1), average="macro")

        # test_labeled: log only, never used for checkpointing
        tl_prob = predict_proba(model, tl_ld, device)
        tl_f1   = f1_score(tl_labels, tl_prob.argmax(1), average="macro")
        tl_kb   = (tl_prob.argmax(1)[tl_labels == KB_IDX] == KB_IDX).mean()

        log_rows.append({"epoch": epoch, "val_f1": va_f1,
                         "test_f1": tl_f1, "test_kb_rec": tl_kb})

        if va_f1 > best_va_f1:
            best_va_f1 = va_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_te_prob = predict_proba(model, te_ld, device).copy()
            marker = "*"
        else:
            marker = " "

        lr = opt.param_groups[0]["lr"]
        print(f"  ep{epoch:03d}{marker} val={va_f1:.4f} "
              f"[test={tl_f1:.4f} kb_rec={tl_kb:.3f}] lr={lr:.2e}", flush=True)

    return best_state, best_va_f1, best_te_prob, pd.DataFrame(log_rows)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed",    type=int, default=42)
    p.add_argument("--device",  type=str, default="cuda:0")
    p.add_argument("--resplit", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tr_raw  = build_df(TRAIN_CSV, "train")
    va_raw  = build_df(VAL_CSV,   "val")
    te_df   = build_df(TEST_CSV,  "test")
    tl_df   = build_df(TEST_LABEL_CSV, "test")

    full_df = pd.concat([tr_raw, va_raw], ignore_index=True)\
                .sample(frac=1, random_state=args.seed).reset_index(drop=True)

    split_path = KAGGLE / "splits" / f"widecnn_s{args.seed}.csv"
    if split_path.is_file() and not args.resplit:
        sp    = pd.read_csv(split_path)
        tr_df = full_df[full_df["id"].isin(sp[sp["fold"]=="train"]["id"])].reset_index(drop=True)
        va_df = full_df[full_df["id"].isin(sp[sp["fold"]=="valid"]["id"])].reset_index(drop=True)
        print(f"Loaded split s{args.seed}: train={len(tr_df)} val={len(va_df)}")
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=args.seed)
        ti, vi = next(sss.split(full_df, full_df["label_id"].values))
        tr_df = full_df.iloc[ti].reset_index(drop=True)
        va_df = full_df.iloc[vi].reset_index(drop=True)
        rows  = ([{"id": r["id"], "fold": "train"} for _, r in tr_df.iterrows()] +
                 [{"id": r["id"], "fold": "valid"} for _, r in va_df.iterrows()])
        split_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(split_path, index=False)
        print(f"New split s{args.seed}: train={len(tr_df)} val={len(va_df)}")

    n_params = sum(p.numel() for p in WideResNet().parameters()) / 1e6
    print(f"WideResNet+Staccato: {n_params:.1f}M params  device={device}")
    print(f"train={len(tr_df)} val={len(va_df)} test={len(te_df)} test_labeled={len(tl_df)}")
    print(f"StaccatoAug prob=0.45 alpha=[0.3,4.0]  ReverseTime prob=0.15")

    t0 = time.time()
    best_state, best_va_f1, best_prob, log = train(tr_df, va_df, te_df, tl_df, device, args.seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROBS_DIR.mkdir(parents=True, exist_ok=True)

    ckpt = MODEL_DIR / f"staccato_s{args.seed}_best.pt"
    torch.save(best_state, ckpt)
    np.save(PROBS_DIR / f"staccato_s{args.seed}_probs.npy", best_prob)
    log.to_csv(REPORT_DIR / f"log_s{args.seed}.csv", index=False)

    print(f"\n{'='*60}")
    print(f"seed={args.seed}  best_val_f1={best_va_f1:.4f}")
    print(f"Elapsed {time.time()-t0:.1f}s  checkpoint: {ckpt}")
    print(f"\nBest epoch test summary (from log):")
    best_row = log.loc[log["val_f1"].idxmax()]
    print(f"  ep{int(best_row.epoch)}  val={best_row.val_f1:.4f}  "
          f"test={best_row.test_f1:.4f}  kb_rec={best_row.test_kb_rec:.3f}")


if __name__ == "__main__":
    main()
