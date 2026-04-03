#!/usr/bin/env python3
"""
evaluate.py
===========
Evaluation script for multimodal channel prediction model.

- Loads best checkpoint
- Evaluates across multiple prediction horizons: P = 1, 5, 10, 20, 50
- Compares all 3 modes (multimodal, channel_only, image_only)
- Saves results to results/evaluation_results.json
- Plots NMSE vs prediction horizon

Usage
-----
    # Evaluate a single model
    python evaluate.py --data-dir dataset/synthetic_001 --checkpoint checkpoints/multimodal_K32_P1_best.pt

    # Compare all modes across horizons
    python evaluate.py --data-dir dataset/synthetic_001 --compare-modes --checkpoint-dir checkpoints/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_loader import ChannelPredictionDataset
from models.channel_predictor import MultimodalChannelPredictor
from utils import nmse, cosine_similarity, load_stats


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    mode: str,
) -> dict:
    """Evaluate model on a dataset. Returns metrics dict."""
    model.eval()
    all_nmse = []
    all_cosim = []
    all_mse = []

    for batch in dataloader:
        channel_history = batch["channel_history"].to(device)
        target = batch["target"].to(device)
        image = batch["image"].to(device) if mode != "channel_only" else None
        time_since = batch["time_since_image"].to(device) if mode == "multimodal" else None

        pred = model(
            image=image,
            channel_history=channel_history if mode != "image_only" else None,
            time_since_image=time_since,
        )

        batch_nmse = nmse(pred, target).item()
        batch_cosim = cosine_similarity(pred, target).item()
        batch_mse = nn.functional.mse_loss(pred, target).item()

        all_nmse.append(batch_nmse)
        all_cosim.append(batch_cosim)
        all_mse.append(batch_mse)

    return {
        "nmse_db": float(np.mean(all_nmse)),
        "cosine_sim": float(np.mean(all_cosim)),
        "mse": float(np.mean(all_mse)),
        "nmse_std": float(np.std(all_nmse)),
        "num_batches": len(all_nmse),
    }


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple[MultimodalChannelPredictor, dict]:
    """Load model from checkpoint file."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["model_config"]
    args = ckpt.get("args", {})

    model = MultimodalChannelPredictor(
        mode=config["mode"],
        embed_dim=config["embed_dim"],
        num_bs_antennas=config["num_bs_antennas"],
        num_subcarriers=config["num_subcarriers"],
        history_len=config["history_len"],
        channel_encoder_type=args.get("channel_encoder_type", "transformer"),
        channel_encoder_layers=args.get("channel_encoder_layers", 2),
        prediction_head_hidden=args.get("prediction_head_hidden", 1024),
        prediction_head_layers=args.get("prediction_head_layers", 3),
        pretrained_image=False,
        dropout=0.0,
        use_time_since_image=config.get("use_time_since_image", True),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    return model, ckpt


def evaluate_single_horizon(
    checkpoint_path: str,
    data_dir: str,
    prediction_horizon: int,
    device: torch.device,
    history_len: int = 32,
    batch_size: int = 64,
    delta_t: float = 0.002,
    channel_mean: np.ndarray = None,
    channel_std: np.ndarray = None,
) -> dict:
    """Evaluate a model at a specific prediction horizon."""
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device)
    mode = ckpt["model_config"]["mode"]
    use_image = (mode != "channel_only")

    ds = ChannelPredictionDataset(
        data_dir=data_dir,
        history_len=history_len,
        prediction_horizon=prediction_horizon,
        split="test",
        channel_mean=channel_mean,
        channel_std=channel_std,
        delta_t=delta_t,
        use_image=use_image,
    )

    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    metrics = evaluate_model(model, loader, device, mode)
    metrics["prediction_horizon"] = prediction_horizon
    metrics["prediction_time_ms"] = prediction_horizon * delta_t * 1000
    metrics["mode"] = mode
    metrics["num_test_samples"] = len(ds)

    return metrics


def plot_results(results: dict, save_path: str):
    """Plot NMSE vs prediction horizon for all modes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    colors = {"multimodal": "#2196F3", "channel_only": "#FF9800", "image_only": "#4CAF50"}
    markers = {"multimodal": "o", "channel_only": "s", "image_only": "^"}

    for mode, mode_results in results.items():
        if not mode_results:
            continue

        horizons = [r["prediction_time_ms"] for r in mode_results]
        nmse_vals = [r["nmse_db"] for r in mode_results]
        cosim_vals = [r["cosine_sim"] for r in mode_results]

        color = colors.get(mode, "#666666")
        marker = markers.get(mode, "o")

        ax1.plot(horizons, nmse_vals, color=color, marker=marker,
                 linewidth=2, markersize=8, label=mode)
        ax2.plot(horizons, cosim_vals, color=color, marker=marker,
                 linewidth=2, markersize=8, label=mode)

    ax1.set_xlabel("Prediction Horizon (ms)", fontsize=12)
    ax1.set_ylabel("NMSE (dB)", fontsize=12)
    ax1.set_title("Channel Prediction: NMSE vs Horizon", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel("Prediction Horizon (ms)", fontsize=12)
    ax2.set_ylabel("Cosine Similarity", fontsize=12)
    ax2.set_title("Channel Prediction: Cosine Similarity vs Horizon", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate channel prediction model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data-dir", type=str, required=True,
                        help="Path to scenario directory")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a single checkpoint file")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory with checkpoints (for --compare-modes)")
    parser.add_argument("--compare-modes", action="store_true",
                        help="Compare all 3 modes across horizons")
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 10, 20, 50],
                        help="Prediction horizons to evaluate")
    parser.add_argument("-K", "--history-len", type=int, default=32,
                        help="Number of past channel measurements")
    parser.add_argument("--delta-t", type=float, default=0.002,
                        help="Time between channel samples (seconds)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stats-file", type=str, default=None,
                        help="Path to normalization stats (.npz)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for results (default: results/)")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.output_dir is None:
        args.output_dir = os.path.join(base_dir, "results")
    os.makedirs(args.output_dir, exist_ok=True)

    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(base_dir, "checkpoints")

    # Load normalization stats
    channel_mean, channel_std = None, None
    stats_path = args.stats_file or os.path.join(args.data_dir, "channel_stats.npz")
    if os.path.exists(stats_path):
        print(f"Loading stats from {stats_path}")
        channel_mean, channel_std = load_stats(stats_path)

    print("=" * 70)
    print("  Channel Prediction Model Evaluation")
    print("=" * 70)
    print(f"  Data:      {args.data_dir}")
    print(f"  Horizons:  {args.horizons}")
    print(f"  Device:    {device}")

    if args.compare_modes:
        modes = ["multimodal", "channel_only", "image_only"]
        all_results = {}

        for mode in modes:
            # Find checkpoint for this mode
            ckpt_pattern = f"{mode}_K{args.history_len}_P*_best.pt"
            ckpt_files = sorted(Path(args.checkpoint_dir).glob(ckpt_pattern))

            if not ckpt_files:
                # Try any checkpoint with this mode
                ckpt_files = sorted(Path(args.checkpoint_dir).glob(f"{mode}_*_best.pt"))

            if not ckpt_files:
                print(f"\n  No checkpoint found for mode '{mode}', skipping.")
                all_results[mode] = []
                continue

            ckpt_path = str(ckpt_files[0])
            print(f"\n  Mode: {mode}")
            print(f"  Checkpoint: {ckpt_path}")

            mode_results = []
            for P in args.horizons:
                try:
                    metrics = evaluate_single_horizon(
                        checkpoint_path=ckpt_path,
                        data_dir=args.data_dir,
                        prediction_horizon=P,
                        device=device,
                        history_len=args.history_len,
                        batch_size=args.batch_size,
                        delta_t=args.delta_t,
                        channel_mean=channel_mean,
                        channel_std=channel_std,
                    )
                    mode_results.append(metrics)
                    print(f"    P={P:3d} ({metrics['prediction_time_ms']:6.1f}ms): "
                          f"NMSE={metrics['nmse_db']:8.2f} dB, "
                          f"CosSim={metrics['cosine_sim']:.4f}, "
                          f"samples={metrics['num_test_samples']}")
                except (ValueError, FileNotFoundError) as e:
                    print(f"    P={P:3d}: SKIPPED ({e})")

            all_results[mode] = mode_results

        # Save results
        results_path = os.path.join(args.output_dir, "evaluation_results.json")
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to {results_path}")

        # Plot
        plot_path = os.path.join(args.output_dir, "nmse_vs_horizon.png")
        plot_results(all_results, plot_path)

    elif args.checkpoint:
        print(f"\n  Checkpoint: {args.checkpoint}")
        horizon_results = []
        for P in args.horizons:
            try:
                metrics = evaluate_single_horizon(
                    checkpoint_path=args.checkpoint,
                    data_dir=args.data_dir,
                    prediction_horizon=P,
                    device=device,
                    history_len=args.history_len,
                    batch_size=args.batch_size,
                    delta_t=args.delta_t,
                    channel_mean=channel_mean,
                    channel_std=channel_std,
                )
                horizon_results.append(metrics)
                print(f"  P={P:3d} ({metrics['prediction_time_ms']:6.1f}ms): "
                      f"NMSE={metrics['nmse_db']:8.2f} dB, "
                      f"CosSim={metrics['cosine_sim']:.4f}")
            except (ValueError, FileNotFoundError) as e:
                print(f"  P={P:3d}: SKIPPED ({e})")

        results_path = os.path.join(args.output_dir, "evaluation_results.json")
        with open(results_path, "w") as f:
            json.dump({"single_model": horizon_results}, f, indent=2)
        print(f"\nResults saved to {results_path}")

        plot_results({"model": horizon_results}, os.path.join(args.output_dir, "nmse_vs_horizon.png"))

    else:
        print("ERROR: Specify --checkpoint or --compare-modes")
        sys.exit(1)


if __name__ == "__main__":
    main()
