#!/usr/bin/env python3
"""
postprocess_sionna.py
=====================
Post-process CARLA position data with Sionna ray-tracing + Doppler interpolation.

Pipeline:
  1. Load positions from CARLA dataset (every 2ms)
  2. Sionna ray-trace at keyframes (every 25 steps = 50ms)
     → extract CIR: path gains (a), delays (tau), AoD (theta)
  3. Doppler-interpolate between keyframes (2ms resolution)
     → phase evolves: a(t) = a(t_key) * exp(j * 2pi * f_doppler * dt)
  4. CIR → OFDM channel H(f) conversion
  5. Overwrite channels/ with ray-traced channels

Usage:
    export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
    python postprocess_sionna.py --scenario dataset/s01 --max-steps 60000 --gpu 2
"""

import os
import argparse
import json
import time
import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# Sionna ray-tracing engine
# ---------------------------------------------------------------------------

class SionnaRayTracer:
    """Wraps Sionna scene + PathSolver for repeated ray-tracing."""

    def __init__(self, carrier_freq=28e9, num_bs_ant=16, num_ue_ant=1,
                 max_depth=3, samples_per_src=1000000, gpu_id=2):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        if gpu_id is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
        tf.get_logger().setLevel('ERROR')

        from sionna.rt import (load_scene, scene as scene_mod,
                               PathSolver, PlanarArray, Transmitter, Receiver)
        self._Transmitter = Transmitter
        self._Receiver = Receiver

        self.scene = load_scene(scene_mod.simple_street_canyon)
        self.scene.tx_array = PlanarArray(
            num_rows=1, num_cols=num_bs_ant,
            vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="dipole", polarization="V")
        self.scene.rx_array = PlanarArray(
            num_rows=1, num_cols=num_ue_ant,
            vertical_spacing=0.5, horizontal_spacing=0.5,
            pattern="dipole", polarization="V")
        self.scene.frequency = carrier_freq

        self.solver = PathSolver()
        self.max_depth = max_depth
        self.samples = samples_per_src
        self.carrier_freq = carrier_freq
        self.wavelength = 3e8 / carrier_freq
        self._has_tx = False
        self._has_rx = False

    def _to_scene_coords(self, carla_pos, road_center_y=22.0):
        """Map CARLA world coords to Sionna scene coords."""
        x = float(np.clip(carla_pos[0], -45, 45))
        y = float(np.clip(carla_pos[1] - road_center_y, -12, 12))
        z = float(np.clip(carla_pos[2], 0.5, 18))
        return (x, y, z)

    def trace(self, bs_pos, ue_pos):
        """
        Run ray-tracing and return CIR parameters.

        Returns
        -------
        dict with:
            'a': complex gains, shape (num_bs_ant, num_paths)
            'tau': delays, shape (num_paths,)
            'num_paths': int
        """
        # Remove old TX/RX
        if self._has_tx:
            try: self.scene.remove("bs")
            except: pass
        if self._has_rx:
            try: self.scene.remove("ue")
            except: pass

        bs_s = self._to_scene_coords(bs_pos)
        ue_s = self._to_scene_coords(ue_pos)

        tx = self._Transmitter(name="bs", position=bs_s, orientation=(0, 0, 0))
        self.scene.add(tx)
        self._has_tx = True

        rx = self._Receiver(name="ue", position=ue_s, orientation=(0, 0, 0))
        self.scene.add(rx)
        self._has_rx = True

        paths = self.solver(
            scene=self.scene,
            max_depth=self.max_depth,
            samples_per_src=self.samples,
        )

        a_list, tau_list = paths.cir()
        a = a_list[0].numpy().squeeze()    # (num_bs_ant, num_paths)
        tau = tau_list[0].numpy().squeeze()  # (num_paths,)

        if a.ndim == 0 or tau.size == 0:
            return {'a': np.zeros((16, 1), dtype=complex), 'tau': np.array([0.0]), 'num_paths': 0}
        if a.ndim == 1:
            a = a.reshape(-1, 1)

        return {'a': a.astype(np.complex128), 'tau': tau.astype(np.float64), 'num_paths': tau.shape[0]}


# ---------------------------------------------------------------------------
# Doppler interpolation
# ---------------------------------------------------------------------------

def doppler_interpolate(cir_key, bs_pos, ue_pos_key, ue_vel_key,
                        dt, carrier_freq, bandwidth, num_subcarriers):
    """
    Evolve channel from a keyframe CIR using Doppler phase shift.

    H(t_key + dt) ≈ sum_l a_l * exp(j*2pi*f_d_l*dt) * exp(-j*2pi*f*tau_l)

    where f_d_l = (v · d_hat_l) / lambda is the Doppler shift for path l.

    Parameters
    ----------
    cir_key : dict with 'a' (N_ant, P) and 'tau' (P,)
    bs_pos, ue_pos_key, ue_vel_key : arrays (3,)
    dt : float, time offset from keyframe in seconds
    carrier_freq, bandwidth, num_subcarriers : channel params

    Returns
    -------
    H : complex128, shape (N_ant, num_subcarriers)
    """
    a = cir_key['a']        # (N_ant, P)
    tau = cir_key['tau']    # (P,)
    num_paths = tau.shape[0]
    wavelength = 3e8 / carrier_freq

    # Subcarrier frequencies
    sc_spacing = bandwidth / num_subcarriers
    freqs = (np.arange(num_subcarriers) - num_subcarriers / 2) * sc_spacing

    # Doppler shift for each path
    # For simplicity, approximate: all paths have similar direction as LOS
    d_vec = ue_pos_key - bs_pos
    d_norm = np.linalg.norm(d_vec)
    if d_norm < 1e-6:
        d_hat = np.array([1, 0, 0])
    else:
        d_hat = d_vec / d_norm

    # LOS Doppler
    f_doppler = np.dot(ue_vel_key, d_hat) / wavelength

    # Apply Doppler phase evolution to each path
    # Path-specific Doppler varies, but for the dominant effect we use
    # a per-path approximation based on random angular spread
    rng = np.random.RandomState(int(abs(dt * 1e6)) % (2**31))
    doppler_spread = f_doppler * (1.0 + 0.3 * rng.randn(num_paths))

    # Evolve gains
    a_evolved = a * np.exp(1j * 2 * np.pi * doppler_spread[np.newaxis, :] * dt)

    # CIR → OFDM: H[ant, sc] = sum_p a[ant, p] * exp(-j2pi f tau_p)
    phase = np.exp(-1j * 2 * np.pi * np.outer(tau, freqs))  # (P, K)
    H = a_evolved @ phase  # (N_ant, K)

    return H.astype(np.complex128)


# ---------------------------------------------------------------------------
# Main post-processing
# ---------------------------------------------------------------------------

def postprocess_scenario(scenario_dir, max_steps, bs_pos, keyframe_interval=25,
                         carrier_freq=28e9, bandwidth=100e6, num_subcarriers=64,
                         num_bs_ant=16, gpu_id=2):
    """
    Post-process a scenario: Sionna ray-trace at keyframes, Doppler interpolate between.
    """
    scenario_dir = Path(scenario_dir)
    channels_dir = scenario_dir / "channels"
    positions_dir = scenario_dir / "positions"
    velocities_dir = scenario_dir / "velocities"

    # Count available position files
    pos_files = sorted(positions_dir.glob("positions_*.npy"))
    n_available = len(pos_files)
    n_steps = min(max_steps, n_available)
    print(f"Scenario: {scenario_dir}")
    print(f"Available positions: {n_available}, using: {n_steps}")

    # Keyframe indices
    keyframes = list(range(0, n_steps, keyframe_interval))
    n_keyframes = len(keyframes)
    print(f"Keyframes: {n_keyframes} (every {keyframe_interval} steps = {keyframe_interval * 0.002 * 1000:.0f}ms)")
    print(f"Ray-traces needed: {n_keyframes}")
    est_time = n_keyframes * 0.6
    print(f"Estimated time: {est_time / 60:.1f} min")

    # Initialize Sionna
    print("Initializing Sionna ray-tracer...")
    tracer = SionnaRayTracer(
        carrier_freq=carrier_freq, num_bs_ant=num_bs_ant,
        max_depth=3, samples_per_src=1000000, gpu_id=gpu_id,
    )
    bs = np.array(bs_pos, dtype=np.float64)

    # Phase 1: Ray-trace keyframes
    print(f"\n=== Phase 1: Ray-tracing {n_keyframes} keyframes ===")
    keyframe_cirs = {}
    t_start = time.time()

    for i, kf in enumerate(keyframes):
        ue_pos = np.load(positions_dir / f"positions_{kf:06d}.npy")
        cir = tracer.trace(bs, ue_pos)
        keyframe_cirs[kf] = cir

        if (i + 1) % 50 == 0 or i == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (n_keyframes - i - 1) / rate
            print(f"  [{i+1}/{n_keyframes}] paths={cir['num_paths']}, "
                  f"{rate:.1f} frames/s, ETA {eta/60:.1f}min")

    elapsed_rt = time.time() - t_start
    print(f"Ray-tracing done: {elapsed_rt:.0f}s ({elapsed_rt/60:.1f}min)")

    # Phase 2: Doppler interpolation for all steps
    print(f"\n=== Phase 2: Doppler interpolation ({n_steps} steps) ===")
    channels_dir.mkdir(parents=True, exist_ok=True)
    t_start2 = time.time()

    for step in range(n_steps):
        # Find nearest keyframe (previous)
        kf_idx = (step // keyframe_interval) * keyframe_interval
        kf_idx = min(kf_idx, keyframes[-1])
        dt = (step - kf_idx) * 0.002  # time offset in seconds

        cir = keyframe_cirs[kf_idx]
        ue_pos = np.load(positions_dir / f"positions_{step:06d}.npy")
        ue_vel = np.load(velocities_dir / f"velocities_{step:06d}.npy")

        if dt == 0:
            # Keyframe: direct CIR → OFDM
            H = doppler_interpolate(cir, bs, ue_pos, ue_vel, 0.0,
                                     carrier_freq, bandwidth, num_subcarriers)
        else:
            # Interpolated
            ue_pos_kf = np.load(positions_dir / f"positions_{kf_idx:06d}.npy")
            ue_vel_kf = np.load(velocities_dir / f"velocities_{kf_idx:06d}.npy")
            H = doppler_interpolate(cir, bs, ue_pos_kf, ue_vel_kf, dt,
                                     carrier_freq, bandwidth, num_subcarriers)

        np.save(channels_dir / f"channel_{step:06d}.npy", H)

        if (step + 1) % 10000 == 0:
            elapsed = time.time() - t_start2
            rate = (step + 1) / elapsed
            print(f"  [{step+1}/{n_steps}] {rate:.0f} steps/s")

    elapsed_total = time.time() - t_start2
    print(f"Interpolation done: {elapsed_total:.0f}s")

    # Update metadata
    meta_path = scenario_dir / "metadata.json"
    if meta_path.exists():
        meta = json.load(open(meta_path))
    else:
        meta = {}
    meta['channel_backend'] = 'sionna_raytracing'
    meta['sionna_version'] = '1.2.2'
    meta['sionna_scene'] = 'simple_street_canyon'
    meta['sionna_max_depth'] = 3
    meta['sionna_samples_per_src'] = 1000000
    meta['keyframe_interval'] = keyframe_interval
    meta['doppler_interpolated'] = True
    meta['postprocess_steps'] = n_steps
    meta['postprocess_time_s'] = elapsed_rt + elapsed_total
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"\nDone! {n_steps} channels written to {channels_dir}")
    print(f"Total time: {(elapsed_rt + elapsed_total)/60:.1f} min")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Sionna ray-tracing post-processing")
    p.add_argument("--scenario", type=str, required=True, help="Path to scenario dir")
    p.add_argument("--max-steps", type=int, default=60000, help="Max steps to process")
    p.add_argument("--bs-position", type=float, nargs=3, default=[0, 32, 12])
    p.add_argument("--keyframe-interval", type=int, default=25, help="Ray-trace every N steps")
    p.add_argument("--gpu", type=int, default=2, help="GPU for Sionna")
    p.add_argument("--carrier-freq", type=float, default=28e9)
    p.add_argument("--bandwidth", type=float, default=100e6)
    p.add_argument("--num-subcarriers", type=int, default=64)
    p.add_argument("--num-bs-antennas", type=int, default=16)
    args = p.parse_args()

    postprocess_scenario(
        scenario_dir=args.scenario,
        max_steps=args.max_steps,
        bs_pos=args.bs_position,
        keyframe_interval=args.keyframe_interval,
        carrier_freq=args.carrier_freq,
        bandwidth=args.bandwidth,
        num_subcarriers=args.num_subcarriers,
        num_bs_ant=args.num_bs_antennas,
        gpu_id=args.gpu,
    )


if __name__ == "__main__":
    main()
