#!/usr/bin/env python3
"""
train.py
========
Training script for the multimodal channel prediction model.

Supports three modes:
  - multimodal:   image + channel history
  - channel_only: channel history only (ablation)
  - image_only:   image only (ablation)

Features:
  - MSE loss on real/imaginary parts
  - NMSE (dB) and cosine similarity as assessment metrics
  - AdamW optimizer with cosine LR schedule + linear warmup
  - Early stopping on validation NMSE
  - Saves best checkpoint to checkpoints/

Usage
-----
    # Generate synthetic data first (if no CARLA data)
    python generate_synthetic.py --num-steps 5000

    # Train multimodal model
    python train.py --data-dir dataset/synthetic_001 --mode multimodal --epochs 50

    # Train channel-only ablation
    python train.py --data-dir dataset/synthetic_001 --mode channel_only --epochs 50
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset_loader import ChannelPredictionDataset, create_dataloaders
from models.channel_predictor import MultimodalChannelPredictor
from utils import nmse, cosine_similarity, compute_dataset_stats, save_stats, load_stats


# ---------------------------------------------------------------------------
# Cosine schedule with warmup
# ---------------------------------------------------------------------------

class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    """Cosine annealing with linear warmup."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            scale = self.last_epoch / max(self.warmup_steps, 1)
            return [base_lr * scale for base_lr in self.base_lrs]
        else:
            # Cosine decay
            progress = (self.last_epoch - self.warmup_steps) / max(
                self.total_steps - self.warmup_steps, 1
            )
            cosine_scale = 0.5 * (1.0 + math.cos(math.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_scale
                for base_lr in self.base_lrs
            ]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    mode: str,
) -> dict:
    """Train for one epoch. Returns dict of averaged metrics."""
    model.train()
    total_loss = 0.0
    total_nmse = 0.0
    total_cosim = 0.0
    num_batches = 0

    for batch in dataloader:
        channel_history = batch["channel_history"].to(device)
        target = batch["target"].to(device)
        image = batch["image"].to(device) if mode != "channel_only" else None
        time_since = batch["time_since_image"].to(device) if mode == "multimodal" else None

        # Forward
        pred = model(
            image=image,
            channel_history=channel_history if mode != "image_only" else None,
            time_since_image=time_since,
        )

        # Loss
        loss = criterion(pred, target)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # Metrics (detached)
        with torch.no_grad():
            batch_nmse = nmse(pred, target).item()
            batch_cosim = cosine_similarity(pred, target).item()

        total_loss += loss.item()
        total_nmse += batch_nmse
        total_cosim += batch_cosim
        num_batches += 1

    return {
        "loss": total_loss / max(num_batches, 1),
        "nmse_db": total_nmse / max(num_batches, 1),
        "cosine_sim": total_cosim / max(num_batches, 1),
    }


@torch.no_grad()
def run_validation(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mode: str,
) -> dict:
    """Run model assessment on a dataset. Returns dict of averaged metrics."""
    model.eval()
    total_loss = 0.0
    total_nmse = 0.0
    total_cosim = 0.0
    num_batches = 0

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

        loss = criterion(pred, target)
        batch_nmse = nmse(pred, target).item()
        batch_cosim = cosine_similarity(pred, target).item()

        total_loss += loss.item()
        total_nmse += batch_nmse
        total_cosim += batch_cosim
        num_batches += 1

    return {
        "loss": total_loss / max(num_batches, 1),
        "nmse_db": total_nmse / max(num_batches, 1),
        "cosine_sim": total_cosim / max(num_batches, 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train multimodal channel prediction model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--data-dir", type=str, nargs='+', required=True,
                        help="Path(s) to scenario directories (supports multiple for multi-scenario)")
    parser.add_argument("--stats-file", type=str, default=None,
                        help="Path to pre-computed normalization stats (.npz). If None, will compute.")

    # Model
    parser.add_argument("--mode", type=str, default="multimodal",
                        choices=["multimodal", "channel_only", "image_only"],
                        help="Model mode")
    parser.add_argument("--embed-dim", type=int, default=256,
                        help="Embedding dimension")
    parser.add_argument("--channel-encoder-type", type=str, default="transformer",
                        choices=["transformer", "cnn"],
                        help="Channel encoder architecture")
    parser.add_argument("--channel-encoder-layers", type=int, default=2,
                        help="Number of channel encoder layers")
    parser.add_argument("--image-encoder-type", type=str, default="resnet",
                        choices=["resnet", "depth"],
                        help="Image encoder: resnet (ImageNet) or depth (MiDaS pretrained)")
    parser.add_argument("--prediction-head-hidden", type=int, default=1024,
                        help="Hidden dim of prediction MLP")
    parser.add_argument("--prediction-head-layers", type=int, default=3,
                        help="Number of prediction MLP layers")

    # Data params
    parser.add_argument("-K", "--history-len", type=int, default=32,
                        help="Number of past channel measurements")
    parser.add_argument("-P", "--prediction-horizon", type=int, default=1,
                        help="Steps ahead to predict")
    parser.add_argument("--delta-t", type=float, default=0.002,
                        help="Time between channel samples (seconds)")

    # Training
    parser.add_argument("--epochs", type=int, default=50,
                        help="Maximum number of epochs")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Peak learning rate")
    parser.add_argument("--min-lr", type=float, default=1e-6,
                        help="Minimum learning rate for cosine schedule")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="Weight decay for AdamW")
    parser.add_argument("--warmup-epochs", type=int, default=3,
                        help="Number of warmup epochs")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience (epochs)")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="DataLoader workers")
    parser.add_argument("--no-normalize", action="store_true",
                        help="Disable channel normalization")

    # Channel params
    parser.add_argument("--num-bs-antennas", type=int, default=16)
    parser.add_argument("--num-subcarriers", type=int, default=64)

    # Output
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory for checkpoints (default: checkpoints/)")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Run name for checkpoint file (default: auto-generated)")

    # Device
    parser.add_argument("--device", type=str, default=None,
                        help="Device (default: auto-detect)")

    args = parser.parse_args()

    # Setup
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    if args.run_name is None:
        args.run_name = f"{args.mode}_K{args.history_len}_P{args.prediction_horizon}"

    print("=" * 70)
    print("  Multimodal Channel Prediction - Training")
    print("=" * 70)
    print(f"  Mode:        {args.mode}")
    print(f"  Data:        {len(args.data_dir)} scenarios")
    print(f"  History K:   {args.history_len}")
    print(f"  Horizon P:   {args.prediction_horizon}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  LR:          {args.lr}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Device:      {device}")
    print(f"  Checkpoint:  {args.checkpoint_dir}/{args.run_name}")
    print("=" * 70)

    # --- Normalize data_dir to list ---
    data_dirs = args.data_dir if isinstance(args.data_dir, list) else [args.data_dir]
    print(f"  Scenarios: {len(data_dirs)}")
    for d in data_dirs:
        print(f"    {d}")

    # --- Compute / load normalization stats ---
    channel_mean, channel_std = None, None
    if not args.no_normalize:
        stats_path = args.stats_file
        if stats_path is None:
            # Use parent dir for multi-scenario
            parent = os.path.dirname(data_dirs[0])
            stats_path = os.path.join(parent, "channel_stats.npz")

        if os.path.exists(stats_path):
            print(f"Loading normalization stats from {stats_path}")
            channel_mean, channel_std = load_stats(stats_path)
        else:
            print(f"Computing normalization stats from {data_dirs[0]} ...")
            channel_mean, channel_std = compute_dataset_stats(
                data_dirs[0],
                num_bs_antennas=args.num_bs_antennas,
                num_subcarriers=args.num_subcarriers,
            )
            save_stats(channel_mean, channel_std, stats_path)
            print(f"Stats saved to {stats_path}")

        print(f"  Channel mean range: [{channel_mean.min():.4e}, {channel_mean.max():.4e}]")
        print(f"  Channel std range:  [{channel_std.min():.4e}, {channel_std.max():.4e}]")

    # --- Create data loaders (multi-scenario) ---
    use_image = (args.mode != "channel_only")
    print(f"\nCreating data loaders (use_image={use_image}, {len(data_dirs)} scenarios)...")

    from dataset_loader import ChannelPredictionDataset, MultiScenarioDataset

    train_datasets, val_datasets, test_datasets = [], [], []
    for d in data_dirs:
        for split, ds_list in [("train", train_datasets), ("val", val_datasets), ("test", test_datasets)]:
            try:
                ds = ChannelPredictionDataset(
                    data_dir=d, history_len=args.history_len,
                    prediction_horizon=args.prediction_horizon, split=split,
                    channel_mean=channel_mean, channel_std=channel_std,
                    delta_t=args.delta_t, use_image=use_image, min_speed=0.5,
                )
                ds_list.append(ds)
                if split == "train":
                    print(f"    {os.path.basename(d)}: {len(ds)} samples")
            except (ValueError, FileNotFoundError) as e:
                print(f"    {os.path.basename(d)} [{split}]: skipped ({e})")

    train_ds = MultiScenarioDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    val_ds = MultiScenarioDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]
    test_ds = MultiScenarioDataset(test_datasets) if len(test_datasets) > 1 else test_datasets[0]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    print(f"  Train: {len(train_ds)} samples, {len(train_loader)} batches")
    print(f"  Val:   {len(val_ds)} samples, {len(val_loader)} batches")
    print(f"  Test:  {len(test_ds)} samples, {len(test_loader)} batches")

    # --- Create model ---
    model = MultimodalChannelPredictor(
        mode=args.mode,
        embed_dim=args.embed_dim,
        num_bs_antennas=args.num_bs_antennas,
        num_subcarriers=args.num_subcarriers,
        history_len=args.history_len,
        channel_encoder_type=args.channel_encoder_type,
        channel_encoder_layers=args.channel_encoder_layers,
        prediction_head_hidden=args.prediction_head_hidden,
        prediction_head_layers=args.prediction_head_layers,
        pretrained_image=(args.mode != "channel_only"),
        dropout=0.1,
        use_time_since_image=(args.mode == "multimodal"),
        image_encoder_type=args.image_encoder_type,
    ).to(device)

    num_params = model.count_parameters()
    print(f"\nModel: {args.mode}")
    print(f"  Parameters: {num_params:,}")
    print(f"  Encoder:    {args.channel_encoder_type}")

    # --- Optimizer and scheduler ---
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)
    scheduler = CosineWarmupScheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=args.min_lr,
    )

    # --- Training loop ---
    best_val_nmse = float("inf")
    patience_counter = 0
    train_history = []

    print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Train NMSE':>10} | {'Val Loss':>10} | {'Val NMSE':>10} | {'Val CosSim':>10} | {'LR':>10} | {'Time':>6}")
    print("-" * 95)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, args.mode,
        )

        # Validate
        val_metrics = run_validation(model, val_loader, criterion, device, args.mode)

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"{epoch:5d} | {train_metrics['loss']:10.6f} | {train_metrics['nmse_db']:10.2f} dB | "
            f"{val_metrics['loss']:10.6f} | {val_metrics['nmse_db']:10.2f} dB | "
            f"{val_metrics['cosine_sim']:10.4f} | {current_lr:10.2e} | {elapsed:5.1f}s"
        )

        # Record history
        train_history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_nmse_db": train_metrics["nmse_db"],
            "train_cosine_sim": train_metrics["cosine_sim"],
            "val_loss": val_metrics["loss"],
            "val_nmse_db": val_metrics["nmse_db"],
            "val_cosine_sim": val_metrics["cosine_sim"],
            "lr": current_lr,
            "time_s": elapsed,
        })

        # Early stopping / best model
        if val_metrics["nmse_db"] < best_val_nmse:
            best_val_nmse = val_metrics["nmse_db"]
            patience_counter = 0

            # Save best checkpoint
            ckpt_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_nmse_db": best_val_nmse,
                "val_cosine_sim": val_metrics["cosine_sim"],
                "model_config": model.get_config(),
                "args": vars(args),
            }, ckpt_path)
            print(f"  >> New best model saved (NMSE: {best_val_nmse:.2f} dB)")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch} (patience={args.patience})")
                break

    # --- Final test assessment ---
    print("\n" + "=" * 70)
    print("  Final Assessment on Test Set")
    print("=" * 70)

    # Load best model
    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_best.pt")
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best checkpoint from epoch {checkpoint['epoch']}")

    test_metrics = run_validation(model, test_loader, criterion, device, args.mode)
    print(f"  Test Loss:       {test_metrics['loss']:.6f}")
    print(f"  Test NMSE:       {test_metrics['nmse_db']:.2f} dB")
    print(f"  Test Cosine Sim: {test_metrics['cosine_sim']:.4f}")

    # Save training history
    history_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_history.json")
    with open(history_path, "w") as f:
        json.dump({
            "args": vars(args),
            "history": train_history,
            "test_metrics": test_metrics,
            "best_val_nmse_db": best_val_nmse,
            "num_parameters": num_params,
        }, f, indent=2)
    print(f"\nTraining history saved to {history_path}")
    print(f"Best checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
