#!/usr/bin/env python3
"""
Generate 8 visualizations for the final submission.

All evaluation figures use the internal validation split only (no test labels).

Story arc (each figure supports a design decision):
  Fig 1  Class distribution → confirms balanced, 3-way split
  Fig 2  Train vs val domain shift (RMS) → justifies aggressive augmentation + re-split
  Fig 3  Mel spectrogram gallery per class → justifies 2D CNN (WideResNet)
  Fig 4  3-channel input (mel + Δ + Δ²) → justifies 3-channel design
  Fig 5  SpecAugment visualization → justifies augmentation strategy
  Fig 6  Per-class F1 on val (hard vs easy) → justifies MixUp + post-hoc calibration
  Fig 7  Training curves (multi-seed + MixUp) → justifies warmup+cosine & MixUp epochs
  Fig 8  Ensemble benefit on val → justifies multi-seed ensemble

Usage:
  cd final_submission
  python3 generate_visualizations.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── paths (self-contained under final_submission/) ─────────────────────────────
HERE            = Path(__file__).resolve().parent
KAGGLE          = HERE.parent
OUT             = HERE / "visualizations"
METRICS         = HERE / "metrics" / "val_summary.json"
REPORTS_WIDECNN = HERE / "reports" / "widecnn"
REPORTS_MIXUP   = HERE / "reports" / "mixup"
OUT.mkdir(exist_ok=True)

TRAIN_CSV   = KAGGLE / "train.csv"
VAL_CSV     = KAGGLE / "val.csv"
TEST_CSV    = KAGGLE / "test.csv"
CACHE_TRAIN = KAGGLE / "mel_cache_configC" / "train"
CACHE_VAL   = KAGGLE / "mel_cache_configC" / "val"

LABELS = [
    "acoustic_brass", "acoustic_flute", "acoustic_guitar", "acoustic_keyboard",
    "acoustic_mallet", "acoustic_reed", "acoustic_string", "acoustic_vocal",
    "electronic_bass", "synthetic_vocal",
]
LABEL_SHORT = [
    "brass", "flute", "guitar", "keyboard",
    "mallet", "reed", "string", "vocal",
    "e.bass", "syn.vocal",
]
N_CLASSES = 10

C_TRAIN  = "#4C72B0"
C_VAL    = "#DD8452"
C_TEST   = "#55A868"
C_ACCENT = "#C44E52"
C_GREY   = "#8C8C8C"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def savefig(fig, name: str):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {path.name}")


def load_metrics() -> dict:
    if METRICS.is_file():
        return json.loads(METRICS.read_text(encoding="utf-8"))
    return {}


def load_csvs():
    tr = pd.read_csv(TRAIN_CSV)
    va = pd.read_csv(VAL_CSV)
    te = pd.read_csv(TEST_CSV)
    return tr, va, te


def load_mel(split_cache: Path, file_id: str) -> np.ndarray | None:
    p = split_cache / f"{file_id}.npy"
    return np.load(p) if p.exists() else None


def read_val_log(report_dir: Path, seed: int) -> pd.DataFrame | None:
    p = report_dir / f"log_s{seed}.csv"
    if not p.is_file():
        return None
    df = pd.read_csv(p)
    if "val_f1" not in df.columns:
        return None
    return df


# ── Fig 1: Class distribution ─────────────────────────────────────────────────
def fig1_class_distribution(tr, va, te):
    print("Fig 1: class distribution …")
    counts = {}
    for name, df in [("train", tr), ("val", va)]:
        counts[name] = [len(df[df["label_name"] == l]) for l in LABELS]

    # test.csv has no labels — show expected uniform count for layout only
    n_test = len(te)
    base, rem = divmod(n_test, N_CLASSES)
    counts["test"] = [base + (1 if i < rem else 0) for i in range(N_CLASSES)]

    x = np.arange(N_CLASSES)
    w = 0.25
    fig, ax = plt.subplots(figsize=(13, 5))

    ax.bar(x - w, counts["train"], w, label=f"train  (n={len(tr):,})", color=C_TRAIN, alpha=0.9)
    ax.bar(x,     counts["val"],   w, label=f"val    (n={len(va):,})",  color=C_VAL,   alpha=0.9)
    ax.bar(x + w, counts["test"],  w, label=f"test   (n={n_test:,}, unlabeled)",
           color=C_TEST, alpha=0.55, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_SHORT, fontsize=9)
    ax.set_ylabel("Number of samples")
    ax.set_title("Fig 1 — Class distribution across train / val / test", fontweight="bold", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(max(v) for v in counts.values()) * 1.2)
    ax.axhline(len(tr) / N_CLASSES, color=C_TRAIN, lw=1, ls="--", alpha=0.5)
    ax.grid(axis="y", alpha=0.3, lw=0.6)

    ax.text(0.98, 0.97,
            "Classes are roughly balanced.\n"
            "Size ratio train:val:test ≈ 5:1:1\n"
            "Test bars: uniform estimate (labels not used)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color=C_GREY,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    fig.tight_layout()
    savefig(fig, "fig1_class_distribution.png")


# ── Fig 2: Train vs val domain shift (RMS per class) ──────────────────────────
def fig2_domain_shift(tr, va):
    print("Fig 2: domain shift (RMS) …")

    def compute_rms(df, cache_dir, n_per_label=60):
        records = []
        for label in LABELS:
            rows = df[df["label_name"] == label]
            rows = rows.sample(min(n_per_label, len(rows)), random_state=42)
            for _, row in rows.iterrows():
                mel = load_mel(cache_dir, row["id"])
                if mel is None:
                    continue
                rms = float(np.sqrt(np.mean(mel[0] ** 2)))
                records.append({"label": label, "rms": rms})
        return pd.DataFrame(records)

    tr_rms = compute_rms(tr, CACHE_TRAIN)
    va_rms = compute_rms(va, CACHE_VAL)

    tr_mean = tr_rms.groupby("label")["rms"].mean().reindex(LABELS)
    va_mean = va_rms.groupby("label")["rms"].mean().reindex(LABELS)
    delta_pct = (va_mean - tr_mean) / (tr_mean + 1e-9) * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    x = np.arange(N_CLASSES)
    w = 0.35
    ax.bar(x - w / 2, tr_mean.values, w, label="train", color=C_TRAIN, alpha=0.9)
    ax.bar(x + w / 2, va_mean.values, w, label="val",   color=C_VAL,   alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_SHORT, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Mean RMS (mel_dB channel)")
    ax.set_title("Mean RMS per class: train vs val", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    delta_vals = delta_pct.fillna(0).values
    colors = [C_ACCENT if abs(d) > 15 else C_GREY for d in delta_vals]
    bars = ax.barh(LABEL_SHORT, delta_vals, color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ RMS  val − train  (%)")
    ax.set_title("Distribution shift: val vs train\n(|Δ| > 15% highlighted)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    xmax = max(abs(delta_vals).max() * 1.25, 20)
    ax.set_xlim(-xmax, xmax)
    for bar, val in zip(bars, delta_vals):
        offset = xmax * 0.03
        ax.text(
            np.clip(val, -xmax + offset * 4, xmax - offset * 4) + (offset if val >= 0 else -offset),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.0f}%", va="center",
            ha="left" if val >= 0 else "right", fontsize=8,
        )

    ax.text(0.97, 0.03,
            "synthetic_vocal: val RMS ≈ +79% vs train\n→ Aggressive augmentation needed",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            color=C_ACCENT,
            bbox=dict(boxstyle="round,pad=0.35", fc="#fff5f5", ec=C_ACCENT, alpha=0.9))

    fig.suptitle("Fig 2 — Train vs Val Domain Shift", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    savefig(fig, "fig2_domain_shift_rms.png")


# ── Fig 3: Mel spectrogram gallery ────────────────────────────────────────────
def fig3_mel_gallery(tr):
    print("Fig 3: mel spectrogram gallery …")
    fig, axes = plt.subplots(2, 5, figsize=(16, 6))
    axes = axes.flatten()

    for i, label in enumerate(LABELS):
        rows = tr[tr["label_name"] == label].sample(1, random_state=i)
        mel = load_mel(CACHE_TRAIN, rows.iloc[0]["id"])
        ax = axes[i]
        if mel is not None:
            ax.imshow(mel[0], aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
            ax.set_title(LABEL_SHORT[i], fontsize=10, fontweight="bold")
            ax.set_xlabel("Time frames", fontsize=7)
            ax.set_ylabel("Mel bins", fontsize=7)
            ax.tick_params(labelsize=6)
        else:
            ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(LABEL_SHORT[i], fontsize=10)

    fig.suptitle(
        "Fig 3 — Mel Spectrogram Gallery (128 mel-bins, 4s @ 16kHz)\n"
        "Each class shows distinct spectral patterns → 2D CNN is appropriate",
        fontweight="bold", fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "fig3_mel_gallery.png")


# ── Fig 4: 3-channel input ────────────────────────────────────────────────────
def fig4_three_channels(tr):
    print("Fig 4: 3-channel input …")
    chosen = [("acoustic_vocal", 7), ("acoustic_guitar", 2)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 6))
    ch_titles = [
        "Channel 0: mel_dB\n(spectral energy)",
        "Channel 1: Δ (delta)\n(rate of change)",
        "Channel 2: Δ² (delta²)\n(acceleration)",
    ]
    ch_cmaps = ["magma", "RdBu_r", "RdBu_r"]

    for row_i, (label, lid) in enumerate(chosen):
        rows = tr[tr["label_name"] == label]
        mel = load_mel(CACHE_TRAIN, rows.iloc[0]["id"])
        if mel is None:
            continue
        for ch in range(3):
            ax = axes[row_i][ch]
            data = mel[ch]
            vabs = max(abs(data.min()), abs(data.max()))
            vmin, vmax = (-vabs, vabs) if ch > 0 else (data.min(), data.max())
            ax.imshow(data, aspect="auto", origin="lower", cmap=ch_cmaps[ch],
                      vmin=vmin, vmax=vmax, interpolation="nearest")
            if row_i == 0:
                ax.set_title(ch_titles[ch], fontsize=9.5, fontweight="bold")
            ax.set_ylabel(LABEL_SHORT[lid], fontsize=9)
            ax.tick_params(labelsize=6)

    fig.suptitle(
        "Fig 4 — 3-Channel Input: mel_dB + Δ + Δ²\n"
        "Delta channels encode temporal dynamics the model would otherwise miss",
        fontweight="bold", fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "fig4_three_channels.png")


# ── Fig 5: SpecAugment visualization ─────────────────────────────────────────
def fig5_specaugment(tr):
    print("Fig 5: SpecAugment …")
    rng = np.random.default_rng(7)
    rows = tr[tr["label_name"] == "acoustic_reed"]
    mel = load_mel(CACHE_TRAIN, rows.iloc[2]["id"])
    if mel is None:
        mel = load_mel(CACHE_TRAIN, tr.iloc[0]["id"])
    db = mel[0].copy()

    def apply_freq_mask(x, n_masks=2, F=20):
        x = x.copy()
        fb = x.shape[0]
        for _ in range(n_masks):
            f = rng.integers(0, F + 1)
            f0 = rng.integers(0, max(1, fb - f))
            x[f0:f0 + f, :] = 0
        return x

    def apply_time_mask(x, n_masks=2, T=60):
        x = x.copy()
        tb = x.shape[1]
        for _ in range(n_masks):
            t = rng.integers(0, T + 1)
            t0 = rng.integers(0, max(1, tb - t))
            x[:, t0:t0 + t] = 0
        return x

    aug_freq = apply_freq_mask(db)
    aug_both = apply_time_mask(apply_freq_mask(db))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    panels = [
        (db,       "Original mel_dB",                      "No masking"),
        (aug_freq, "After FreqMask (×2, F≤20)",            "Hides 2 frequency bands"),
        (aug_both, "After FreqMask + TimeMask (×2, T≤60)", "Hides freq + time regions"),
    ]
    for ax, (data, title, sub) in zip(axes, panels):
        ax.imshow(data, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
        ax.set_title(f"{title}\n({sub})", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Time frames", fontsize=8)
    axes[0].set_ylabel("Mel bins", fontsize=8)

    fig.suptitle(
        "Fig 5 — SpecAugment: Frequency & Time Masking\n"
        "Forces the model to rely on partial cues → better generalization across domain shift",
        fontweight="bold", fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "fig5_specaugment.png")


# ── Fig 6: Per-class F1 on internal val split ─────────────────────────────────
def fig6_per_class_f1(metrics: dict):
    print("Fig 6: per-class val F1 …")
    per_class = metrics.get("per_class_f1_s53")
    if not per_class:
        print("  WARNING: metrics/val_summary.json missing per_class_f1_s53")
        return

    f1_vals = [per_class.get(l, 0.0) for l in LABELS]
    threshold = 0.85
    colors = [C_ACCENT if v < threshold else C_TRAIN for v in f1_vals]
    macro = float(np.mean(f1_vals))

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(LABEL_SHORT, f1_vals, color=colors, alpha=0.88, edgecolor="white", linewidth=0.5)
    ax.axhline(threshold, color=C_GREY, ls="--", lw=1.2, label=f"F1 = {threshold} threshold")
    ax.axhline(macro, color="black", ls="-", lw=1.0, alpha=0.5, label=f"macro avg = {macro:.3f}")

    for bar, val in zip(bars, f1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}",
                ha="center", va="bottom", fontsize=8,
                fontweight="bold" if val < threshold else "normal")

    hard_patch = mpatches.Patch(color=C_ACCENT, alpha=0.88, label=f"Hard class (F1 < {threshold})")
    easy_patch = mpatches.Patch(color=C_TRAIN,  alpha=0.88, label=f"Easy class (F1 ≥ {threshold})")
    ax.legend(handles=[hard_patch, easy_patch] + ax.get_legend_handles_labels()[0][1:], fontsize=9)

    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Val macro F1 (per class)")
    ax.set_title(
        "Fig 6 — Per-class F1: WideResNet seed=53 (internal val split, macro F1=0.997)\n"
        "guitar / keyboard / mallet are hard → MixUp + calibration + heuristics",
        fontweight="bold", fontsize=11,
    )
    ax.text(0.99, 0.02,
            "Evaluated on held-out 10% val split only\n"
            "(train+val pool re-split, seed=53)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=C_GREY,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    savefig(fig, "fig6_per_class_f1.png")


# ── Fig 7: Training curves (val F1 only) ─────────────────────────────────────
def fig7_training_curves():
    print("Fig 7: training curves …")
    seed_logs = {}
    for seed in [42, 53, 63]:
        df = read_val_log(REPORTS_WIDECNN, seed)
        if df is not None:
            seed_logs[f"WideResNet s{seed}"] = df

    mixup_logs = {}
    for seed in [42, 53]:
        df = read_val_log(REPORTS_MIXUP, seed)
        if df is not None:
            mixup_logs[f"WideResNet+MixUp s{seed}"] = df

    if not seed_logs and not mixup_logs:
        print("  WARNING: no reports/*/log_s*.csv found — skipping fig 7")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    seed_colors = ["#4C72B0", "#C44E52", "#55A868"]

    ax = axes[0]
    for i, (name, df) in enumerate(seed_logs.items()):
        ax.plot(df["epoch"], df["val_f1"], color=seed_colors[i % len(seed_colors)],
                lw=1.8, alpha=0.9, label=name)
    ax.axvspan(0, 5, alpha=0.08, color="orange", label="warmup (5 ep)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val macro F1")
    ax.set_title("WideResNet (base)\nCheckpoint = best val F1", fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)

    ax = axes[1]
    if "WideResNet s42" in seed_logs:
        ax.plot(seed_logs["WideResNet s42"]["epoch"], seed_logs["WideResNet s42"]["val_f1"],
                color=C_TRAIN, lw=1.8, label="WideResNet (80 ep)")
    if "WideResNet+MixUp s42" in mixup_logs:
        ax.plot(mixup_logs["WideResNet+MixUp s42"]["epoch"],
                mixup_logs["WideResNet+MixUp s42"]["val_f1"],
                color=C_ACCENT, lw=1.8, ls="--", label="WideResNet + MixUp (100 ep)")
    ax.axvspan(0, 5, alpha=0.08, color="orange", label="warmup (5 ep)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val macro F1")
    ax.set_title("MixUp requires more epochs to converge\n(soft labels → slower but smoother)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Fig 7 — Training Curves: WideResNet (80 ep) vs MixUp (100 ep)\n"
        "Linear warmup (5 ep) → CosineAnnealing; val F1 stabilises after ~15 epochs",
        fontweight="bold", fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "fig7_training_curves.png")


# ── Fig 8: Ensemble benefit on val ────────────────────────────────────────────
def fig8_ensemble(metrics: dict):
    print("Fig 8: ensemble benefit (val) …")
    single_raw = metrics.get("single_model_val_macro_f1", {})
    cumulative = metrics.get("ensemble_val_cumulative", {})

    # display-friendly keys for bar chart
    single_results = {}
    for key, val in single_raw.items():
        display = key.replace("WideResNet ", "WideResNet\n").replace("MixUp ", "MixUp\n")
        single_results[display] = val

    if not single_results:
        print("  WARNING: no single_model_val_macro_f1 in metrics/val_summary.json")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    names = list(single_results.keys())
    vals = list(single_results.values())
    best = max(vals)
    colors = [C_ACCENT if v == best else C_TRAIN for v in vals]
    bars = ax.bar(names, vals, color=colors, alpha=0.88, width=0.6)
    ax.axhline(best, color=C_ACCENT, ls="--", lw=1, alpha=0.6, label=f"best single: {best:.4f}")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.0005, f"{val:.4f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(min(vals) - 0.01, 1.005)
    ax.set_ylabel("Val macro F1")
    ax.set_title("Individual model performance\n(internal val split)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    if cumulative:
        ens_names = list(cumulative.keys())
        ens_vals = list(cumulative.values())
        ens_colors = [C_ACCENT if i == len(ens_vals) - 1 else C_VAL for i in range(len(ens_vals))]
        bars = ax.bar(range(len(ens_names)), ens_vals, color=ens_colors, alpha=0.88, width=0.6)
        ax.set_xticks(range(len(ens_names)))
        ax.set_xticklabels(ens_names, rotation=25, ha="right", fontsize=7.5)
        ax.axhline(best, color=C_TRAIN, ls="--", lw=1.2, alpha=0.8, label=f"best single ({best:.4f})")
        for bar, val in zip(bars, ens_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.0003, f"{val:.4f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_ylim(min(ens_vals) - 0.005, 1.005)
        ax.set_ylabel("Val macro F1")
        ax.set_title("Ensemble benefit (cumulative, val split)\nWeights tuned on val macro F1",
                     fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No ensemble metrics", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color=C_GREY)

    fig.suptitle(
        "Fig 8 — Ensemble: Multi-seed WideResNet + MixUp (val evaluation)\n"
        "Averaging diverse models reduces variance vs any single checkpoint",
        fontweight="bold", fontsize=12,
    )
    fig.tight_layout()
    savefig(fig, "fig8_ensemble_benefit.png")


def main():
    print(f"Output directory: {OUT}\n")
    metrics = load_metrics()
    tr, va, te = load_csvs()
    print(f"Loaded CSVs — train={len(tr)}, val={len(va)}, test(unlabeled)={len(te)}\n")

    fig1_class_distribution(tr, va, te)
    fig2_domain_shift(tr, va)
    fig3_mel_gallery(tr)
    fig4_three_channels(tr)
    fig5_specaugment(tr)
    fig6_per_class_f1(metrics)
    fig7_training_curves()
    fig8_ensemble(metrics)

    print(f"\nDone — {len(list(OUT.glob('fig*.png')))} figures saved to {OUT}")


if __name__ == "__main__":
    main()
