#!/usr/bin/env python3
"""
channel_sim_sionna.py
=====================
Sionna ray-tracing based channel simulator for CARLA data collection.

Replaces the geometric model in channel_sim.py with physically accurate
ray-tracing from NVIDIA Sionna, using a built-in street canyon scene.

Usage:
    from channel_sim_sionna import SionnaChannelSimulator

    sim = SionnaChannelSimulator()
    H = sim.generate_channel(bs_pos=[0, 32, 12], ue_pos=[20, 22, 1.5])
    # H.shape == (16, 64), complex128

Requirements:
    pip install sionna
    export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6  (if needed)
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
from dataclasses import dataclass
from typing import Optional

# Lazy TF/Sionna import to avoid loading on import
_tf = None
_sionna_loaded = False
_scene = None
_solver = None


def _ensure_sionna():
    """Lazy-load TensorFlow and Sionna."""
    global _tf, _sionna_loaded, _scene, _solver
    if _sionna_loaded:
        return

    import tensorflow as tf
    _tf = tf
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    tf.get_logger().setLevel('ERROR')

    from sionna.rt import (load_scene, scene as scene_module,
                           PathSolver, PlanarArray)

    # Load street canyon scene once
    _scene = load_scene(scene_module.simple_street_canyon)
    _solver = PathSolver()
    _sionna_loaded = True


@dataclass
class SionnaChannelConfig:
    """Configuration for Sionna-based channel simulation."""
    carrier_freq: float = 28.0e9
    bandwidth: float = 100.0e6
    num_subcarriers: int = 64
    num_bs_antennas: int = 16
    num_ue_antennas: int = 1
    max_depth: int = 3          # ray-tracing bounces
    samples_per_src: int = 1000000  # ray samples
    gpu_id: Optional[int] = None


class SionnaChannelSimulator:
    """
    Sionna ray-tracing channel simulator.

    Uses Sionna's built-in simple_street_canyon scene with BS and UE
    positions from CARLA to compute physically accurate channel matrices.
    """

    def __init__(self, config: Optional[SionnaChannelConfig] = None):
        self.cfg = config or SionnaChannelConfig()

        if self.cfg.gpu_id is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(self.cfg.gpu_id)

        _ensure_sionna()

        from sionna.rt import PlanarArray

        # Configure antenna arrays
        _scene.tx_array = PlanarArray(
            num_rows=1, num_cols=self.cfg.num_bs_antennas,
            vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="dipole", polarization="V"
        )
        _scene.rx_array = PlanarArray(
            num_rows=1, num_cols=self.cfg.num_ue_antennas,
            vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="dipole", polarization="V"
        )
        _scene.frequency = self.cfg.carrier_freq

        # Precompute subcarrier frequencies
        sc_spacing = self.cfg.bandwidth / self.cfg.num_subcarriers
        self.freqs = (
            np.arange(self.cfg.num_subcarriers) - self.cfg.num_subcarriers / 2
        ) * sc_spacing

        self._tx_added = False
        self._rx_added = False

    def generate_channel(
        self,
        bs_pos: np.ndarray,
        ue_pos: np.ndarray,
        ue_vel: np.ndarray = None,
        t: float = 0.0,
    ) -> np.ndarray:
        """
        Compute OFDM channel via Sionna ray-tracing.

        Parameters
        ----------
        bs_pos : array (3,) — BS position [x, y, z] in meters
        ue_pos : array (3,) — UE position [x, y, z] in meters
        ue_vel : array (3,) — UE velocity (unused, for API compat)
        t : float — simulation time (unused, for API compat)

        Returns
        -------
        H : np.ndarray, shape (num_bs_antennas, num_subcarriers), complex128
        """
        from sionna.rt import Transmitter, Receiver

        # Remove previous TX/RX
        if self._tx_added:
            try:
                _scene.remove("bs")
            except Exception:
                pass
        if self._rx_added:
            try:
                _scene.remove("ue")
            except Exception:
                pass

        # Map CARLA coords to scene coords
        # simple_street_canyon is roughly [-50,50] x [-30,30] x [0,20]
        # We scale/offset CARLA positions to fit the scene
        bs_scene = self._carla_to_scene(bs_pos)
        ue_scene = self._carla_to_scene(ue_pos)

        tx = Transmitter(name="bs", position=bs_scene, orientation=[0, 0, 0])
        _scene.add(tx)
        self._tx_added = True

        rx = Receiver(name="ue", position=ue_scene, orientation=[0, 0, 0])
        _scene.add(rx)
        self._rx_added = True

        # Ray-trace
        paths = _solver(
            scene=_scene,
            max_depth=self.cfg.max_depth,
            samples_per_src=self.cfg.samples_per_src,
        )

        # Extract CIR
        a_list, tau_list = paths.cir()
        a = a_list[0].numpy().squeeze()   # (num_bs_antennas, num_paths)
        tau = tau_list[0].numpy().squeeze()  # (num_paths,)

        # Handle edge case: no paths found
        if a.ndim == 0 or tau.size == 0:
            return np.zeros(
                (self.cfg.num_bs_antennas, self.cfg.num_subcarriers),
                dtype=np.complex128
            )

        if a.ndim == 1:
            a = a.reshape(-1, 1)

        # CIR → OFDM: H[ant, sc] = sum_path a[ant, path] * exp(-j2pi f tau)
        num_paths = tau.shape[0]
        # Vectorized: (num_paths, num_sc) phase matrix
        phase = np.exp(-1j * 2 * np.pi * np.outer(tau, self.freqs))  # (P, K)
        H = a @ phase  # (N_ant, P) @ (P, K) = (N_ant, K)

        return H.astype(np.complex128)

    def _carla_to_scene(self, pos):
        """
        Map CARLA world coordinates to Sionna scene coordinates.

        simple_street_canyon is a ~100m street along x-axis.
        We center the road at y=0, and offset positions accordingly.
        """
        # CARLA road is at Y~22, BS at Y=32
        # Scene canyon is along x-axis, y=0 is center
        x = float(pos[0])  # along the street
        y = float(pos[1]) - 22.0  # center road at y=0
        z = float(pos[2])

        # Clamp to scene bounds
        x = float(np.clip(x, -45, 45))
        y = float(np.clip(y, -12, 12))
        z = float(np.clip(z, 0.5, 18))

        return (x, y, z)


# ---------------------------------------------------------------------------
# Drop-in replacement interface (matches channel_sim.py)
# ---------------------------------------------------------------------------

# Alias for backward compatibility
ChannelConfig = SionnaChannelConfig


class ChannelSimulator(SionnaChannelSimulator):
    """Backward-compatible wrapper matching channel_sim.py interface."""

    def __init__(self, config=None):
        if config is not None and not isinstance(config, SionnaChannelConfig):
            # Convert from old ChannelConfig
            sionna_cfg = SionnaChannelConfig(
                carrier_freq=getattr(config, 'carrier_freq', 28e9),
                bandwidth=getattr(config, 'bandwidth', 100e6),
                num_subcarriers=getattr(config, 'num_subcarriers', 64),
                num_bs_antennas=getattr(config, 'num_bs_antennas', 16),
                num_ue_antennas=getattr(config, 'num_ue_antennas', 1),
            )
            super().__init__(sionna_cfg)
        else:
            super().__init__(config)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing Sionna channel simulator...")
    cfg = SionnaChannelConfig(gpu_id=2, samples_per_src=500000)
    sim = SionnaChannelSimulator(cfg)

    bs = np.array([0.0, 32.0, 12.0])
    ue = np.array([20.0, 22.0, 1.5])

    import time
    t0 = time.time()
    H = sim.generate_channel(bs, ue)
    t1 = time.time()
    print(f"  H shape: {H.shape}, dtype: {H.dtype}")
    print(f"  |H| mean: {np.abs(H).mean():.4e}")
    print(f"  |H| max:  {np.abs(H).max():.4e}")
    print(f"  Time: {t1-t0:.2f}s")

    # Test multiple positions
    for dx in [0, 10, 20, 30]:
        ue2 = np.array([dx, 22.0, 1.5])
        H2 = sim.generate_channel(bs, ue2)
        d = np.linalg.norm(ue2 - bs)
        print(f"  UE=({dx},22,1.5), d={d:.1f}m, |H|={np.abs(H2).mean():.4e}")

    print("Self-test passed!")
