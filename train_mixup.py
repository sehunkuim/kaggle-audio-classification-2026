#!/usr/bin/env python3
"""
WideResNet + MixUp augmentation — ConfigC+ mel features, no pretrained weights.

MixUp mixes pairs of training samples (input + soft labels) to force smoother
decision boundaries across instrument families. Trained 100 epochs (longer to
converge than vanilla cross-entropy).

Checkpoints by best validation macro F1.
Used in final ensemble as the diversity component.

Usage:
  python3 train_mixup.py --seed 42
  python3 train_mixup.py --seed 53

Outputs:
  checkpoints/mixup/mixup_s<seed>_best.pt
  probs/mixup_s<seed>_probs.npy
  reports/mixup/log_s<seed>.csv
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
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.amp import GradScaler, autocast

from dataset import (
    KAGGLE, NUM_CLASSES, TEST_BATCH_SIZE,
    WEIGHT_DECAY, VAL_RATIO,
    MelDataset, make_loader, predict_proba,
    build_df, build_test_df, build_labeled_test_df, _filter_cached,
    TRAIN_CSV, VAL_CSV, TRAIN_DIR, VAL_DIR,
)
from model import WideResNet

HERE = Path(__file__).resolve().parent
KAGGLE = HERE.parent

MODEL_DIR  = HERE / "checkpoints" / "mixup"
REPORT_DIR = HERE / "reports" / "mixup"
PROBS_DIR  = HERE / "probs"

EPOCHS        = 100
BATCH_SIZE    = 64
LR            = 3e-4
WARMUP_EPOCHS = 5
LOG_EVERY     = 5
MIXUP_ALPHA   = 0.4


def mixup_batch(xb, yb, n_classes, alpha=MIXUP_ALPHA):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(xb.size(0), device=xb.device)
    x_mix = lam * xb + (1 - lam) * xb[idx]
    y_a = F.one_hot(yb, n_classes).float()
    y_b = F.one_hot(yb[idx], n_classes).float()
    return x_mix, lam * y_a + (1 - lam) * y_b


def mixup_criterion(logits, y_soft):
    return -(y_soft * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def train(tr_df, va_df, te_df, tl_df, device, seed):
    tr_ld = make_loader(
        MelDataset(tr_df, augment=True,
                   freq_mask=20, time_mask=60,
                   num_freq_masks=2, num_time_masks=2,
                   gain_prob=0.5, gain_min=0.7, gain_max=1.3,
                   noise_prob=0.3, noise_std=0.03),
        shuffle=True, batch=BATCH_SIZE,
    )
    va_ld = make_loader(MelDataset(va_df, augment=False), shuffle=False, batch=TEST_BATCH_SIZE)
    te_ld = make_loader(MelDataset(te_df, augment=False), shuffle=False, batch=TEST_BATCH_SIZE)
    tl_ld = make_loader(MelDataset(tl_df, augment=False), shuffle=False, batch=TEST_BATCH_SIZE)
    tl_labels = tl_df["label_id"].values

    model  = WideResNet(NUM_CLASSES, in_ch=3, dropout=0.4).to(device)
    n_par  = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"WideResNet+MixUp: {n_par:.1f}M params", flush=True)

    opt    = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-3, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-6)
    sched  = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[WARMUP_EPOCHS])
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    va_labels = va_df["label_id"].values
    best_va_f1, best_va_state, best_te_prob = 0.0, None, None
    train_log = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(device), yb.to(device)
            x_mix, y_soft = mixup_batch(xb, yb, NUM_CLASSES)
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=device.type == "cuda"):
                loss = mixup_criterion(model(x_mix), y_soft)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        cur_lr = opt.param_groups[0]["lr"]

        va_prob = predict_proba(model, va_ld, device)
        va_f1   = f1_score(va_labels, va_prob.argmax(1), average="macro")
        tl_prob = predict_proba(model, tl_ld, device)
        tl_f1   = f1_score(tl_labels, tl_prob.argmax(1), average="macro")
        train_log.append({"epoch": epoch, "val_f1": va_f1, "test_labeled_f1": tl_f1})

        if va_f1 > best_va_f1:
            best_va_f1    = va_f1
            best_va_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_te_prob  = predict_proba(model, te_ld, device).copy()
            marker = "*"
        else:
            marker = " "

        print(
            f"  ep{epoch:03d}{marker} val={va_f1:.4f} test_labeled={tl_f1:.4f} "
            f"best={best_va_f1:.4f} lr={cur_lr:.2e}",
            flush=True,
        )

    return best_va_state, best_va_f1, best_te_prob, pd.DataFrame(train_log)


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

    tr_raw  = build_df(TRAIN_CSV, TRAIN_DIR, "train")
    va_raw  = build_df(VAL_CSV, VAL_DIR, "val")
    te_df   = _filter_cached(build_test_df())
    tl_df   = _filter_cached(build_labeled_test_df())
    full_df = _filter_cached(
        pd.concat([tr_raw, va_raw], ignore_index=True)
        .sample(frac=1, random_state=args.seed).reset_index(drop=True)
    )

    split_path = KAGGLE / "splits" / f"widecnn_s{args.seed}.csv"
    if split_path.is_file() and not args.resplit:
        sp    = pd.read_csv(split_path)
        tr_df = full_df[full_df["id"].isin(sp[sp["fold"] == "train"]["id"])].reset_index(drop=True)
        va_df = full_df[full_df["id"].isin(sp[sp["fold"] == "valid"]["id"])].reset_index(drop=True)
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

    print(
        f"Device: {device}"
        + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
        + f"  test_labeled={len(tl_df)}"
    )
    t0 = time.time()
    best_state, best_f1, best_prob, log = train(tr_df, va_df, te_df, tl_df, device, args.seed)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROBS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt = MODEL_DIR / f"mixup_s{args.seed}_best.pt"
    torch.save(best_state, ckpt)
    np.save(PROBS_DIR / f"mixup_s{args.seed}_probs.npy", best_prob)
    log.to_csv(REPORT_DIR / f"log_s{args.seed}.csv", index=False)

    print(f"\n{'='*60}")
    print(f"MixUp seed={args.seed}  best_val_f1={best_f1:.4f}")
    print(f"Elapsed {time.time()-t0:.1f}s  checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
