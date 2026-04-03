"""
generate_synthetic.py
=====================
Generate a synthetic dataset matching the expected format for testing the
training pipeline WITHOUT needing a running CARLA instance.

Uses the existing channel_sim.py geometric channel simulator for realistic
channel sequences, and generates simple synthetic "images" (colored rectangles
representing vehicles on a road background).

Usage
-----
    python generate_synthetic.py [--output-dir dataset/synthetic_001] [--num-steps 5000] [--seed 42]

The output follows the same directory layout as collect_data.py:
    dataset/scenario_XXX/
        images/frame_NNNNNN.png
        channels/channel_NNNNNN.npy    # complex128, (16, 64)
        positions/positions_NNNNNN.npy # float64, (3,)
        velocities/velocities_NNNNNN.npy # float64, (3,)
        metadata.json
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from channel_sim import ChannelSimulator, ChannelConfig


# ---------------------------------------------------------------------------
# Synthetic image generation
# ---------------------------------------------------------------------------

def generate_road_image(
    ue_pos: np.ndarray,
    bs_pos: np.ndarray,
    width: int = 640,
    height: int = 480,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Generate a simple synthetic RGB image showing a 2-lane road with a
    colored rectangle representing the vehicle (UE).

    The image simulates a top-down or angled camera view from the BS.

    Returns
    -------
    np.ndarray, shape (height, width, 3), uint8
    """
    if rng is None:
        rng = np.random.default_rng()

    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    # Sky (top third)
    draw.rectangle([0, 0, width, height // 3], fill=(135, 206, 235))

    # Ground / terrain (middle)
    draw.rectangle([0, height // 3, width, height], fill=(120, 140, 90))

    # Road (two lanes, horizontal across the image)
    road_top = int(height * 0.4)
    road_bottom = int(height * 0.7)
    draw.rectangle([0, road_top, width, road_bottom], fill=(60, 60, 60))

    # Lane marking (dashed center line)
    lane_y = (road_top + road_bottom) // 2
    for x_start in range(0, width, 40):
        draw.rectangle(
            [x_start, lane_y - 1, x_start + 20, lane_y + 1],
            fill=(255, 255, 255),
        )

    # Vehicle (UE) — project position onto image coordinates
    # Simple projection: x maps to image width, y offset maps to road position
    rel_x = ue_pos[0] - bs_pos[0]
    # Map to image x coordinate (assume visible range ~ [-100, 100] m)
    img_x = int(np.clip((rel_x + 100) / 200 * width, 10, width - 10))
    img_y = int((road_top + road_bottom) / 2 + rng.uniform(-15, 15))

    # Draw vehicle rectangle
    vw, vh = 30, 16
    vehicle_color = (rng.integers(100, 255), rng.integers(50, 200), rng.integers(50, 200))
    vehicle_color = tuple(int(c) for c in vehicle_color)
    draw.rectangle(
        [img_x - vw // 2, img_y - vh // 2, img_x + vw // 2, img_y + vh // 2],
        fill=vehicle_color,
        outline=(30, 30, 30),
        width=1,
    )

    # Add a few random "other vehicles" for realism
    n_others = rng.integers(2, 6)
    for _ in range(n_others):
        ox = rng.integers(20, width - 20)
        oy = rng.integers(road_top + 5, road_bottom - 5)
        ow, oh = rng.integers(20, 35), rng.integers(12, 18)
        oc = (rng.integers(80, 220), rng.integers(80, 220), rng.integers(80, 220))
        oc = tuple(int(c) for c in oc)
        draw.rectangle(
            [ox - ow // 2, oy - oh // 2, ox + ow // 2, oy + oh // 2],
            fill=oc,
            outline=(50, 50, 50),
        )

    return np.array(img)


# ---------------------------------------------------------------------------
# Vehicle trajectory generation
# ---------------------------------------------------------------------------

def generate_trajectory(
    num_steps: int,
    delta_t: float = 0.002,
    speed_mean: float = 15.0,
    speed_std: float = 2.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate a smooth vehicle trajectory along a straight road with
    small lateral drift.

    Returns
    -------
    positions : (num_steps, 3) — [x, y, z]
    velocities : (num_steps, 3) — [vx, vy, vz]
    timestamps : (num_steps,) — seconds
    """
    rng = np.random.default_rng(seed)

    timestamps = np.arange(num_steps) * delta_t

    # Speed with slow variation (random walk)
    speed_noise = np.cumsum(rng.normal(0, 0.01, num_steps))
    speed = speed_mean + speed_std * np.tanh(speed_noise)  # bounded

    # Heading with small drift
    heading_noise = np.cumsum(rng.normal(0, 0.001, num_steps))
    heading = heading_noise  # radians, small deviations from x-axis

    vx = speed * np.cos(heading)
    vy = speed * np.sin(heading)
    vz = np.zeros(num_steps)
    velocities = np.column_stack([vx, vy, vz])

    # Integrate positions
    x = np.cumsum(vx * delta_t) + 50.0  # start at x=50
    y = np.cumsum(vy * delta_t) + 5.0   # slight offset from road center
    z = np.full(num_steps, 0.5)          # vehicle height
    positions = np.column_stack([x, y, z])

    return positions, velocities, timestamps


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------

def generate_synthetic_dataset(
    output_dir: str,
    num_steps: int = 5000,
    delta_t: float = 0.002,
    image_interval: int = 50,
    bs_position: list = None,
    seed: int = 42,
    num_bs_antennas: int = 16,
    num_subcarriers: int = 64,
    speed_mean: float = 15.0,
):
    """
    Generate a complete synthetic dataset.

    Parameters
    ----------
    output_dir : str
        Output directory (will be created if needed).
    num_steps : int
        Number of simulation steps (channel samples).
    delta_t : float
        Time between steps in seconds.
    image_interval : int
        Capture an image every N steps.
    bs_position : list
        [x, y, z] of the base station.
    seed : int
        Random seed for reproducibility.
    num_bs_antennas : int
    num_subcarriers : int
    speed_mean : float
        Mean UE speed in m/s.
    """
    if bs_position is None:
        bs_position = [0.0, -20.0, 10.0]

    bs_pos = np.array(bs_position, dtype=np.float64)
    rng = np.random.default_rng(seed)

    # Create directories
    dirs = {
        "images": os.path.join(output_dir, "images"),
        "channels": os.path.join(output_dir, "channels"),
        "positions": os.path.join(output_dir, "positions"),
        "velocities": os.path.join(output_dir, "velocities"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # Generate trajectory
    print(f"Generating trajectory: {num_steps} steps, delta_t={delta_t}s, speed~{speed_mean} m/s")
    positions, velocities, timestamps = generate_trajectory(
        num_steps=num_steps,
        delta_t=delta_t,
        speed_mean=speed_mean,
        seed=seed,
    )

    # Initialize channel simulator
    ch_cfg = ChannelConfig(
        carrier_freq=28.0e9,
        bandwidth=100.0e6,
        num_subcarriers=num_subcarriers,
        num_bs_antennas=num_bs_antennas,
        seed=seed,
    )
    ch_sim = ChannelSimulator(ch_cfg)

    # Generate data
    print(f"Generating channels and images...")
    image_count = 0

    for step in range(num_steps):
        ue_pos = positions[step]
        ue_vel = velocities[step]
        t = timestamps[step]

        # Channel
        H = ch_sim.generate_channel(
            bs_pos=bs_pos,
            ue_pos=ue_pos,
            ue_vel=ue_vel,
            t=t,
        )
        ch_path = os.path.join(dirs["channels"], f"channel_{step:06d}.npy")
        np.save(ch_path, H)

        # Position and velocity
        np.save(os.path.join(dirs["positions"], f"positions_{step:06d}.npy"), ue_pos)
        np.save(os.path.join(dirs["velocities"], f"velocities_{step:06d}.npy"), ue_vel)

        # Image at lower rate
        if step % image_interval == 0:
            img = generate_road_image(ue_pos, bs_pos, rng=rng)
            img_pil = Image.fromarray(img)
            img_path = os.path.join(dirs["images"], f"frame_{step:06d}.png")
            img_pil.save(img_path)
            image_count += 1

        # Progress
        if step > 0 and step % 1000 == 0:
            print(f"  step {step}/{num_steps}  images={image_count}")

    # Save metadata
    metadata = {
        "scenario_type": "synthetic",
        "num_steps": num_steps,
        "delta_t": delta_t,
        "image_interval": image_interval,
        "bs_position": bs_position,
        "seed": seed,
        "num_bs_antennas": num_bs_antennas,
        "num_subcarriers": num_subcarriers,
        "speed_mean_mps": speed_mean,
        "carrier_freq_hz": 28.0e9,
        "bandwidth_hz": 100.0e6,
        "channel_shape": [num_bs_antennas, num_subcarriers],
        "channel_dtype": "complex128",
        "steps_collected": num_steps,
        "images_collected": image_count,
        "timestamp": datetime.now().isoformat(),
        "notes": "Synthetic data generated with channel_sim.py and simple road images.",
    }
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. Generated {num_steps} channels, {image_count} images.")
    print(f"Output: {output_dir}")
    return output_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Generate synthetic dataset for channel prediction testing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "synthetic_001"),
                   help="Output directory")
    p.add_argument("--num-steps", type=int, default=5000,
                   help="Number of channel samples to generate")
    p.add_argument("--delta-t", type=float, default=0.002,
                   help="Time between steps in seconds")
    p.add_argument("--image-interval", type=int, default=50,
                   help="Generate an image every N steps")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed")
    p.add_argument("--num-bs-antennas", type=int, default=16)
    p.add_argument("--num-subcarriers", type=int, default=64)
    p.add_argument("--speed", type=float, default=15.0,
                   help="Mean UE speed in m/s (~54 km/h)")
    p.add_argument("--bs-position", type=float, nargs=3, default=[0.0, -20.0, 10.0],
                   help="BS position [x y z]")

    args = p.parse_args()

    generate_synthetic_dataset(
        output_dir=args.output_dir,
        num_steps=args.num_steps,
        delta_t=args.delta_t,
        image_interval=args.image_interval,
        bs_position=args.bs_position,
        seed=args.seed,
        num_bs_antennas=args.num_bs_antennas,
        num_subcarriers=args.num_subcarriers,
        speed_mean=args.speed,
    )


if __name__ == "__main__":
    main()
