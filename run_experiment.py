#!/usr/bin/env python3
"""Main experiment runner.

Runs all 4 experimental conditions × multiple loss settings × 2 codecs,
then produces summary tables and plots.

Usage:
  conda activate codec_plc
  python run_experiment.py --audio test_audio/sample.wav
  python run_experiment.py --audio test_audio/ --codec both
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv

load_dotenv()

from pipeline import ExperimentConfig, run_pipeline, load_audio
from codec_wrappers import MimiCodec, EncodecCodec


# ────────────────────────── Experiment Conditions ──────────────────────────

SCHEMES = {
    "baseline":          {"enable_piggyback": False, "enable_plc": False, "sacrifice": True},
    "plc_only":          {"enable_piggyback": False, "enable_plc": True,  "sacrifice": True},
    "piggy_fix":         {"enable_piggyback": True,  "enable_plc": True,  "sacrifice": True},
    "piggy_var":         {"enable_piggyback": True,  "enable_plc": True,  "sacrifice": False},
    "piggy_fix_noplc":   {"enable_piggyback": True,  "enable_plc": False, "sacrifice": True},
    "piggy_var_noplc":   {"enable_piggyback": True,  "enable_plc": False, "sacrifice": False},
}

RANDOM_DROP_RATIOS = [0.01, 0.03, 0.05, 0.10, 0.20]
BURST_LENS = [2, 3, 5, 7]
K_VALUES = [2, 4]


def build_configs(
    codec_name: str,
    loss_types: list[str] = ["random", "burst"],
    k_values: list[int] = K_VALUES,
) -> list[ExperimentConfig]:
    """Generate all experiment configurations."""
    configs = []

    for scheme_name, scheme_flags in SCHEMES.items():
        for k in k_values:
            # Skip K variations for schemes that don't use piggyback
            if not scheme_flags["enable_piggyback"] and k != k_values[0]:
                continue

            # Random loss
            if "random" in loss_types:
                for dr in RANDOM_DROP_RATIOS:
                    cfg = ExperimentConfig(
                        codec_name=codec_name,
                        K=k,
                        enable_piggyback=scheme_flags["enable_piggyback"],
                        enable_plc=scheme_flags["enable_plc"],
                        sacrifice=scheme_flags["sacrifice"],
                        loss_type="random",
                        drop_ratio=dr,
                    )
                    configs.append((scheme_name, cfg))

            # Burst loss
            if "burst" in loss_types:
                for bl in BURST_LENS:
                    cfg = ExperimentConfig(
                        codec_name=codec_name,
                        K=k,
                        enable_piggyback=scheme_flags["enable_piggyback"],
                        enable_plc=scheme_flags["enable_plc"],
                        sacrifice=scheme_flags["sacrifice"],
                        loss_type="burst",
                        drop_ratio=0.10,
                        burst_len=bl,
                    )
                    configs.append((scheme_name, cfg))

    return configs


def run_all(
    audio_paths: list[str],
    codec_names: list[str],
    output_dir: str = "results",
) -> pd.DataFrame:
    """Run all experiments and collect results."""
    os.makedirs(output_dir, exist_ok=True)
    rows = []

    for codec_name in codec_names:
        print(f"\n{'='*60}")
        print(f"  Codec: {codec_name}")
        print(f"{'='*60}")

        if codec_name == "mimi":
            codec = MimiCodec()
        elif codec_name == "encodec":
            codec = EncodecCodec(bandwidth=6.0)
        else:
            raise ValueError(f"Unknown codec: {codec_name}")

        codec.load(device="cuda")
        ci = codec.info()
        print(f"  Sample Rate: {ci.sample_rate}, Frame Rate: {ci.frame_rate}, "
              f"Codebooks: {ci.num_codebooks}, Frame: {ci.frame_duration_ms:.1f}ms")

        configs = build_configs(codec_name)
        total = len(configs) * len(audio_paths)
        idx = 0

        for audio_path in audio_paths:
            audio_name = Path(audio_path).stem
            for scheme_name, cfg in configs:
                idx += 1
                label = (f"[{idx}/{total}] {codec_name}/{scheme_name} "
                         f"K={cfg.K} {cfg.loss_type} "
                         f"dr={cfg.drop_ratio:.2f}")
                if cfg.loss_type == "burst":
                    label += f" bl={cfg.burst_len}"

                try:
                    t0 = time.time()
                    result = run_pipeline(audio_path, codec, cfg)
                    elapsed = time.time() - t0

                    row = {
                        "codec": codec_name,
                        "audio": audio_name,
                        "scheme": scheme_name,
                        "K": cfg.K,
                        "sacrifice": cfg.sacrifice,
                        "loss_type": cfg.loss_type,
                        "drop_ratio": cfg.drop_ratio,
                        "burst_len": cfg.burst_len if cfg.loss_type == "burst" else None,
                        "PESQ": result.metrics.get("PESQ", np.nan),
                        "STOI": result.metrics.get("STOI", np.nan),
                        "SI-SDR": result.metrics.get("SI-SDR", np.nan),
                        "frames_received": result.stats.get("frames_received", 0),
                        "frames_piggy_recovered": result.stats.get("frames_piggy_recovered", 0),
                        "frames_token_plc": result.stats.get("frames_token_plc", 0),
                        "frames_total_loss": result.stats.get("frames_total_loss", 0),
                        "actual_loss_ratio": result.stats.get("loss_mask_ratio", 0),
                        "elapsed_s": elapsed,
                    }
                    rows.append(row)
                    print(f"  {label} → PESQ={row['PESQ']:.3f}  "
                          f"STOI={row['STOI']:.3f}  SI-SDR={row['SI-SDR']:.1f}dB  "
                          f"({elapsed:.1f}s)")
                except Exception as e:
                    print(f"  {label} → ERROR: {e}")
                    rows.append({
                        "codec": codec_name, "audio": audio_name,
                        "scheme": scheme_name, "K": cfg.K,
                        "sacrifice": cfg.sacrifice,
                        "loss_type": cfg.loss_type, "drop_ratio": cfg.drop_ratio,
                        "burst_len": cfg.burst_len if cfg.loss_type == "burst" else None,
                        "PESQ": np.nan, "STOI": np.nan, "SI-SDR": np.nan,
                        "error": str(e),
                    })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    return df


# ────────────────────────────── Plotting ──────────────────────────────────

SCHEME_STYLES = {
    "baseline":        {"color": "#e74c3c", "marker": "x", "ls": "--"},
    "plc_only":        {"color": "#f39c12", "marker": "s", "ls": "-"},
    "piggy_fix":       {"color": "#3498db", "marker": "o", "ls": "-"},
    "piggy_var":       {"color": "#2ecc71", "marker": "D", "ls": "-"},
    "piggy_fix_noplc": {"color": "#9b59b6", "marker": "^", "ls": ":"},
    "piggy_var_noplc": {"color": "#1abc9c", "marker": "v", "ls": ":"},
}


def plot_random_loss(df: pd.DataFrame, output_dir: str = "results"):
    """Plot PESQ/STOI vs drop_ratio for random loss, one subplot per codec+K."""
    sub = df[df["loss_type"] == "random"].copy()
    if sub.empty:
        return

    for metric in ["PESQ", "STOI"]:
        codecs = sub["codec"].unique()
        ks = sorted(sub["K"].unique())
        fig, axes = plt.subplots(len(codecs), len(ks),
                                 figsize=(7 * len(ks), 5 * len(codecs)),
                                 squeeze=False)
        fig.suptitle(f"{metric} vs Drop Ratio (Random Loss)", fontsize=16)

        for ci_idx, codec_name in enumerate(codecs):
            for ki, k in enumerate(ks):
                ax = axes[ci_idx][ki]
                for scheme, style in SCHEME_STYLES.items():
                    mask = (sub["codec"] == codec_name) & (sub["scheme"] == scheme)
                    if scheme in ["baseline", "plc_only"]:
                        s = sub[mask]
                    else:
                        s = sub[mask & (sub["K"] == k)]
                    if s.empty:
                        continue
                    s = s.groupby("drop_ratio")[metric].mean().reset_index()
                    ax.plot(s["drop_ratio"], s[metric],
                            marker=style["marker"], ls=style["ls"],
                            color=style["color"], label=scheme, linewidth=2)

                ax.set_xlabel("Drop Ratio")
                ax.set_ylabel(metric)
                ax.set_title(f"{codec_name}, K={k}")
                ax.legend(fontsize=7, loc="lower left")
                ax.grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        path = os.path.join(output_dir, f"random_loss_{metric.lower()}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")


def plot_burst_loss(df: pd.DataFrame, output_dir: str = "results"):
    """Plot PESQ/STOI vs burst_len for burst loss."""
    sub = df[df["loss_type"] == "burst"].copy()
    if sub.empty:
        return

    for metric in ["PESQ", "STOI"]:
        codecs = sub["codec"].unique()
        ks = sorted(sub["K"].unique())
        fig, axes = plt.subplots(len(codecs), len(ks),
                                 figsize=(7 * len(ks), 5 * len(codecs)),
                                 squeeze=False)
        fig.suptitle(f"{metric} vs Burst Length", fontsize=16)

        for ci_idx, codec_name in enumerate(codecs):
            for ki, k in enumerate(ks):
                ax = axes[ci_idx][ki]
                for scheme, style in SCHEME_STYLES.items():
                    mask = (sub["codec"] == codec_name) & (sub["scheme"] == scheme)
                    if scheme in ["baseline", "plc_only"]:
                        s = sub[mask]
                    else:
                        s = sub[mask & (sub["K"] == k)]
                    if s.empty:
                        continue
                    s = s.groupby("burst_len")[metric].mean().reset_index()
                    ax.plot(s["burst_len"], s[metric],
                            marker=style["marker"], ls=style["ls"],
                            color=style["color"], label=scheme, linewidth=2)

                ax.set_xlabel("Burst Length (frames)")
                ax.set_ylabel(metric)
                ax.set_title(f"{codec_name}, K={k}")
                ax.legend(fontsize=7, loc="lower left")
                ax.grid(True, alpha=0.3)

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        path = os.path.join(output_dir, f"burst_loss_{metric.lower()}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")


def plot_scheme_comparison(df: pd.DataFrame, output_dir: str = "results"):
    """Bar chart comparing all schemes at 10% random loss."""
    sub = df[(df["loss_type"] == "random") & (df["drop_ratio"] == 0.10)].copy()
    if sub.empty:
        sub = df[df["loss_type"] == "random"]
        if sub.empty:
            return
        dr = sub["drop_ratio"].mode().iloc[0]
        sub = sub[sub["drop_ratio"] == dr]

    for metric in ["PESQ", "STOI"]:
        grouped = sub.groupby(["codec", "K", "scheme"])[metric].mean().reset_index()
        codecs_list = grouped["codec"].unique()
        ks = sorted(grouped["K"].unique())

        fig, axes = plt.subplots(1, len(codecs_list),
                                 figsize=(8 * len(codecs_list), 6),
                                 squeeze=False)
        fig.suptitle(f"{metric} — Scheme Comparison (10% random loss)", fontsize=14)

        for ci_idx, codec_name in enumerate(codecs_list):
            ax = axes[0][ci_idx]
            d = grouped[grouped["codec"] == codec_name]
            scheme_names = list(SCHEME_STYLES.keys())
            x_pos = np.arange(len(scheme_names))
            width = 0.35

            for ki, k in enumerate(ks):
                vals = []
                for scheme in scheme_names:
                    row = d[(d["scheme"] == scheme) & (d["K"] == k)]
                    vals.append(row[metric].values[0] if len(row) > 0 else 0)
                offset = (ki - 0.5) * width
                bars = ax.bar(x_pos + offset, vals, width, label=f"K={k}",
                              alpha=0.85)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(scheme_names, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel(metric)
            ax.set_title(f"{codec_name}")
            ax.legend()
            ax.grid(True, alpha=0.3, axis="y")

        fig.tight_layout(rect=[0, 0, 1, 0.93])
        path = os.path.join(output_dir, f"scheme_comparison_{metric.lower()}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Plot saved: {path}")


# ──────────────────────────────── Main ────────────────────────────────────

def find_audio_files(path: str) -> list[str]:
    """Find .wav/.flac files from a path (file or directory)."""
    p = Path(path)
    if p.is_file():
        return [str(p)]
    elif p.is_dir():
        files = sorted(p.glob("**/*.wav")) + sorted(p.glob("**/*.flac"))
        return [str(f) for f in files]
    else:
        raise FileNotFoundError(f"Audio path not found: {path}")


def main():
    parser = argparse.ArgumentParser(description="Neural Codec Piggyback FEC + PLC Experiment")
    parser.add_argument("--audio", type=str, required=True,
                        help="Path to audio file or directory")
    parser.add_argument("--codec", type=str, default="both",
                        choices=["mimi", "encodec", "both"],
                        help="Which codec(s) to test")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory for results")
    parser.add_argument("--max-files", type=int, default=5,
                        help="Max number of audio files to process")
    args = parser.parse_args()

    audio_files = find_audio_files(args.audio)[:args.max_files]
    if not audio_files:
        print("No audio files found!")
        sys.exit(1)
    print(f"Found {len(audio_files)} audio file(s)")

    codec_names = ["mimi", "encodec"] if args.codec == "both" else [args.codec]

    df = run_all(audio_files, codec_names, args.output)

    print("\n\nGenerating plots...")
    plot_random_loss(df, args.output)
    plot_burst_loss(df, args.output)
    plot_scheme_comparison(df, args.output)

    # Summary table
    print("\n\n" + "=" * 80)
    print("SUMMARY (averaged across audio files)")
    print("=" * 80)
    summary_cols = ["codec", "scheme", "K", "loss_type", "drop_ratio", "burst_len",
                    "PESQ", "STOI", "SI-SDR"]
    existing = [c for c in summary_cols if c in df.columns]
    summary = df[existing].groupby(
        [c for c in existing if c not in ["PESQ", "STOI", "SI-SDR"]]
    ).agg({"PESQ": "mean", "STOI": "mean", "SI-SDR": "mean"}).reset_index()
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(args.output, "summary.csv"), index=False)
    print(f"\nSummary saved to {args.output}/summary.csv")


if __name__ == "__main__":
    main()
