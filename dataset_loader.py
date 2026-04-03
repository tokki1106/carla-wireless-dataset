"""
dataset_loader.py
=================
Dataset loader for channel prediction: loads synchronized image + channel data.

Given:
  - Past K channel measurements: H[t-K+1], ..., H[t]
  - Image at time t (or nearest available)

Predict:
  - Future channel: H[t+P] (P steps ahead)

Channel shape: (num_bs_antennas, num_subcarriers) = (16, 64), complex
Image: RGB, resized to 224x224

Supports:
  - Temporal train/val/test split (70/15/15, chronological, no leakage)
  - Normalization of channels (separate real/imag)
  - Configurable history length K and prediction horizon P
  - Handling of mismatched temporal resolution between images and channels
  - Synthetic data generation mode for testing without CARLA
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utils import channel_to_real, normalize_channel


# ---------------------------------------------------------------------------
# Image loading and transforms
# ---------------------------------------------------------------------------

def _load_and_preprocess_image(path: str, size: Tuple[int, int] = (224, 224)) -> np.ndarray:
    """
    Load an image from disk, resize to (size), and convert to float32 [0, 1].

    Returns shape (3, H, W) for direct use as a torch tensor.
    """
    from PIL import Image
    img = Image.open(path).convert("RGB")
    img = img.resize(size, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, 3)
    arr = arr.transpose(2, 0, 1)  # (3, H, W)
    return arr


# ImageNet normalization constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _normalize_image(img: np.ndarray) -> np.ndarray:
    """Apply ImageNet normalization to a (3, H, W) float32 image in [0, 1]."""
    return (img - IMAGENET_MEAN) / IMAGENET_STD


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def _discover_scenario_data(scenario_dir: str) -> Dict:
    """
    Scan a scenario directory and return sorted lists of file paths
    with their indices.

    Returns
    -------
    dict with keys:
        "channel_indices": sorted list of int
        "channel_paths": dict int -> str
        "image_indices": sorted list of int
        "image_paths": dict int -> str
        "position_paths": dict int -> str
        "velocity_paths": dict int -> str
        "metadata": dict or None
    """
    scenario_dir = Path(scenario_dir)

    # Channels
    ch_dir = scenario_dir / "channels"
    ch_paths = {}
    if ch_dir.exists():
        for f in sorted(ch_dir.glob("channel_*.npy")):
            idx = int(f.stem.split("_")[-1])
            ch_paths[idx] = str(f)

    # Images
    img_dir = scenario_dir / "images"
    img_paths = {}
    if img_dir.exists():
        for f in sorted(img_dir.glob("frame_*.png")):
            idx = int(f.stem.split("_")[-1])
            img_paths[idx] = str(f)

    # Positions
    pos_dir = scenario_dir / "positions"
    pos_paths = {}
    if pos_dir.exists():
        for f in sorted(pos_dir.glob("positions_*.npy")):
            idx = int(f.stem.split("_")[-1])
            pos_paths[idx] = str(f)

    # Velocities
    vel_dir = scenario_dir / "velocities"
    vel_paths = {}
    if vel_dir.exists():
        for f in sorted(vel_dir.glob("velocities_*.npy")):
            idx = int(f.stem.split("_")[-1])
            vel_paths[idx] = str(f)

    # Metadata
    meta_path = scenario_dir / "metadata.json"
    metadata = None
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)

    ch_indices = sorted(ch_paths.keys())
    img_indices = sorted(img_paths.keys())

    return {
        "channel_indices": ch_indices,
        "channel_paths": ch_paths,
        "image_indices": img_indices,
        "image_paths": img_paths,
        "position_paths": pos_paths,
        "velocity_paths": vel_paths,
        "metadata": metadata,
    }


def _find_nearest_image_index(target_idx: int, image_indices: List[int]) -> Tuple[int, int]:
    """
    Find the image index nearest to target_idx using binary search.

    Returns
    -------
    (nearest_image_idx, abs_distance)
    """
    if not image_indices:
        return -1, -1

    # Binary search for insertion point
    lo, hi = 0, len(image_indices) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if image_indices[mid] < target_idx:
            lo = mid + 1
        else:
            hi = mid

    # Check neighbors
    best_idx = lo
    best_dist = abs(image_indices[lo] - target_idx)

    if lo > 0:
        d = abs(image_indices[lo - 1] - target_idx)
        if d < best_dist:
            best_idx = lo - 1
            best_dist = d

    return image_indices[best_idx], best_dist


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ChannelPredictionDataset(Dataset):
    """
    Loads synchronized image + channel data for prediction.

    Given:
      - Past K channel measurements: H[t-K+1], ..., H[t]
      - Image at time t (or nearest available)

    Predict:
      - Future channel: H[t+P] (P steps ahead)

    Parameters
    ----------
    data_dir : str
        Path to a scenario directory (e.g., dataset/scenario_001/).
    history_len : int
        Number of past channel measurements K (default: 32).
    prediction_horizon : int
        Number of steps P into the future to predict (default: 1).
    split : str
        "train", "val", or "test". Temporal split: 70/15/15.
    channel_mean : np.ndarray or None
        Mean for channel normalization, shape (Na, Nsc, 2). If None, no normalization.
    channel_std : np.ndarray or None
        Std for channel normalization.
    delta_t : float
        Time between consecutive channel samples in seconds (default: 0.002).
    image_size : tuple
        Target image size (default: (224, 224)).
    use_image : bool
        Whether to load images (set False for channel_only mode for speed).
    """

    def __init__(
        self,
        data_dir: str,
        history_len: int = 32,
        prediction_horizon: int = 1,
        split: str = "train",
        channel_mean: Optional[np.ndarray] = None,
        channel_std: Optional[np.ndarray] = None,
        delta_t: float = 0.002,
        image_size: Tuple[int, int] = (224, 224),
        use_image: bool = True,
        min_speed: float = 0.5,
    ):
        super().__init__()

        self.data_dir = data_dir
        self.history_len = history_len
        self.prediction_horizon = prediction_horizon
        self.split = split
        self.delta_t = delta_t
        self.image_size = image_size
        self.use_image = use_image
        self.min_speed = min_speed

        # Normalization stats
        self.channel_mean = channel_mean
        self.channel_std = channel_std

        # Discover data files
        data_info = _discover_scenario_data(data_dir)
        self.channel_indices = data_info["channel_indices"]
        self.channel_paths = data_info["channel_paths"]
        self.image_indices = data_info["image_indices"]
        self.image_paths = data_info["image_paths"]
        self.metadata = data_info["metadata"]

        if len(self.channel_indices) == 0:
            raise FileNotFoundError(f"No channel data found in {data_dir}")

        # Pre-load velocities to filter out stationary UE
        vel_dir = Path(data_dir) / "velocities"
        self._speed_cache = {}
        if vel_dir.exists() and min_speed > 0:
            for f in vel_dir.glob("velocities_*.npy"):
                idx = int(f.stem.split("_")[-1])
                vel = np.load(f)
                self._speed_cache[idx] = float(np.linalg.norm(vel))

        # Build valid sample indices:
        # A valid sample needs indices [t-K+1, ..., t, t+P] all present.
        min_idx = self.channel_indices[0]
        max_idx = self.channel_indices[-1]

        # Set of available indices for O(1) lookup
        available = set(self.channel_indices)

        all_valid = []
        for t in self.channel_indices:
            # Need K past indices ending at t, and target at t+P
            start = t - history_len + 1
            target = t + prediction_horizon
            if start < min_idx or target > max_idx:
                continue
            # Filter out stationary samples
            if self._speed_cache and min_speed > 0:
                speed_t = self._speed_cache.get(t, 0)
                if speed_t < min_speed:
                    continue
            # Check all required indices are present
            valid = True
            for k in range(start, t + 1):
                if k not in available:
                    valid = False
                    break
            if valid and target in available:
                all_valid.append(t)

        if len(all_valid) == 0:
            raise ValueError(
                f"No valid samples found in {data_dir} with K={history_len}, P={prediction_horizon}. "
                f"Channel index range: [{min_idx}, {max_idx}], total channels: {len(self.channel_indices)}"
            )

        # Temporal split (chronological)
        n = len(all_valid)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)

        if split == "train":
            self.valid_indices = all_valid[:n_train]
        elif split == "val":
            self.valid_indices = all_valid[n_train:n_train + n_val]
        elif split == "test":
            self.valid_indices = all_valid[n_train + n_val:]
        else:
            raise ValueError(f"split must be 'train', 'val', or 'test', got '{split}'")

        # Image index array for nearest-image lookup
        self._img_idx_array = np.array(self.image_indices) if self.image_indices else np.array([])

        # Pre-convert normalization stats to torch
        if self.channel_mean is not None:
            self._mean_t = torch.from_numpy(self.channel_mean.astype(np.float32))
            self._std_t = torch.from_numpy(self.channel_std.astype(np.float32))
        else:
            self._mean_t = None
            self._std_t = None

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns
        -------
        dict with keys:
            "channel_history": Tensor (K, Na*Nsc*2) — flattened real channel history
            "target":          Tensor (Na, Nsc, 2)  — target future channel
            "image":           Tensor (3, 224, 224)  — nearest image (or zeros if unavailable)
            "time_since_image": Tensor (1,) — seconds since nearest image
            "sample_index":    int — the time index t for this sample
        """
        t = self.valid_indices[idx]
        K = self.history_len
        P = self.prediction_horizon

        # --- Load channel history ---
        history = []
        for k in range(t - K + 1, t + 1):
            H = np.load(self.channel_paths[k])  # complex128, (Na, Nsc)
            H_real = channel_to_real(H).astype(np.float32)  # (Na, Nsc, 2)
            history.append(H_real)
        history = np.stack(history, axis=0)  # (K, Na, Nsc, 2)

        # --- Load target ---
        H_target = np.load(self.channel_paths[t + P])
        target = channel_to_real(H_target).astype(np.float32)  # (Na, Nsc, 2)

        # --- Normalize channels ---
        if self._mean_t is not None:
            history_t = torch.from_numpy(history)
            target_t = torch.from_numpy(target)
            history_t = normalize_channel(history_t, self._mean_t, self._std_t)
            target_t = normalize_channel(target_t, self._mean_t, self._std_t)
        else:
            history_t = torch.from_numpy(history)
            target_t = torch.from_numpy(target)

        # Flatten history: (K, Na, Nsc, 2) -> (K, Na*Nsc*2)
        history_flat = history_t.reshape(K, -1)

        # --- Load nearest image ---
        time_since_image = torch.tensor([0.0], dtype=torch.float32)

        if self.use_image and len(self.image_indices) > 0:
            nearest_img_idx, dist = _find_nearest_image_index(t, self.image_indices)
            if nearest_img_idx >= 0 and nearest_img_idx in self.image_paths:
                img = _load_and_preprocess_image(self.image_paths[nearest_img_idx], self.image_size)
                img = _normalize_image(img)
                image_t = torch.from_numpy(img)
                time_since_image = torch.tensor([dist * self.delta_t], dtype=torch.float32)
            else:
                image_t = torch.zeros(3, self.image_size[0], self.image_size[1], dtype=torch.float32)
        else:
            image_t = torch.zeros(3, self.image_size[0], self.image_size[1], dtype=torch.float32)

        return {
            "channel_history": history_flat,
            "target": target_t,
            "image": image_t,
            "time_since_image": time_since_image,
            "sample_index": t,
        }


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloaders(
    data_dir: str,
    history_len: int = 32,
    prediction_horizon: int = 1,
    batch_size: int = 32,
    num_workers: int = 4,
    channel_mean: Optional[np.ndarray] = None,
    channel_std: Optional[np.ndarray] = None,
    delta_t: float = 0.002,
    use_image: bool = True,
    min_speed: float = 0.5,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders for a scenario directory.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    loaders = []
    for split in ("train", "val", "test"):
        ds = ChannelPredictionDataset(
            data_dir=data_dir,
            history_len=history_len,
            prediction_horizon=prediction_horizon,
            split=split,
            channel_mean=channel_mean,
            channel_std=channel_std,
            delta_t=delta_t,
            use_image=use_image,
            min_speed=min_speed,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )
        loaders.append(loader)

    return tuple(loaders)


# ---------------------------------------------------------------------------
# Multi-scenario dataset
# ---------------------------------------------------------------------------

class MultiScenarioDataset(Dataset):
    """
    Concatenation of multiple ChannelPredictionDataset instances for
    training across multiple scenarios.
    """

    def __init__(self, datasets: List[ChannelPredictionDataset]):
        self.datasets = datasets
        self.cumulative_sizes = []
        total = 0
        for ds in datasets:
            total += len(ds)
            self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Find which sub-dataset this index belongs to
        for i, cs in enumerate(self.cumulative_sizes):
            if idx < cs:
                if i == 0:
                    return self.datasets[i][idx]
                return self.datasets[i][idx - self.cumulative_sizes[i - 1]]
        raise IndexError(f"Index {idx} out of range")
