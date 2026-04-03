"""
channel_sim.py
==============
Geometric channel model for mmWave OFDM simulation.

Generates frequency-selective channel matrices H(f) for a ULA base station
communicating with a single-antenna UE.  The model superposes a line-of-sight
(LOS) path and several non-LOS (NLOS) reflection paths, each characterized by:
  - complex gain (distance-dependent path loss + phase)
  - angle of departure at the BS (for ULA steering vector)
  - propagation delay  (produces frequency selectivity across subcarriers)
  - Doppler shift      (time variation driven by UE velocity)

Parameters are tuned for the 28 GHz mmWave band with 100 MHz bandwidth.

Usage
-----
    from channel_sim import ChannelSimulator

    sim = ChannelSimulator()
    H = sim.generate_channel(bs_pos, ue_pos, ue_vel)
    # H.shape == (num_bs_antennas, num_subcarriers)  complex128
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Physical / system constants
# ---------------------------------------------------------------------------
SPEED_OF_LIGHT = 3.0e8  # m/s


@dataclass
class ChannelConfig:
    """All tuneable parameters for the channel model."""

    carrier_freq: float = 28.0e9       # Hz  (28 GHz mmWave)
    bandwidth: float = 100.0e6         # Hz  (100 MHz)
    num_subcarriers: int = 64
    num_bs_antennas: int = 16          # ULA at the BS
    num_ue_antennas: int = 1           # single antenna at UE
    antenna_spacing_factor: float = 0.5  # d / lambda  (half-wavelength)

    # Multipath
    num_paths_min: int = 3
    num_paths_max: int = 5

    # Atmospheric absorption at 28 GHz (dB/km, approximate)
    atmospheric_absorption_db_per_km: float = 0.04

    # Reflection parameters
    nlos_excess_delay_max: float = 200e-9   # max extra delay for NLOS (s)
    nlos_gain_penalty_db: float = 10.0      # avg extra loss for NLOS vs LOS

    # Random seed (None = non-deterministic)
    seed: Optional[int] = None


class ChannelSimulator:
    """
    Geometric mmWave OFDM channel simulator.

    Instantiate once (optionally with a custom ChannelConfig), then call
    `generate_channel` for every snapshot.
    """

    def __init__(self, config: Optional[ChannelConfig] = None):
        self.cfg = config or ChannelConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

        # Derived constants (cached)
        self.wavelength = SPEED_OF_LIGHT / self.cfg.carrier_freq
        self.antenna_spacing = self.cfg.antenna_spacing_factor * self.wavelength
        self.subcarrier_spacing = self.cfg.bandwidth / self.cfg.num_subcarriers

        # Subcarrier frequency offsets relative to carrier (centered)
        self.subcarrier_freqs = (
            np.arange(self.cfg.num_subcarriers) - self.cfg.num_subcarriers / 2
        ) * self.subcarrier_spacing  # shape (K,)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def generate_channel(
        self,
        bs_pos: np.ndarray,
        ue_pos: np.ndarray,
        ue_vel: np.ndarray | None = None,
        num_paths: int | None = None,
        t: float = 0.0,
    ) -> np.ndarray:
        """
        Generate the OFDM channel matrix for one snapshot.

        Parameters
        ----------
        bs_pos : array-like, shape (3,)
            Base station position [x, y, z] in metres.
        ue_pos : array-like, shape (3,)
            UE position [x, y, z] in metres.
        ue_vel : array-like, shape (3,) or None
            UE velocity vector [vx, vy, vz] in m/s.  Used for Doppler.
            If None, Doppler is zero.
        num_paths : int or None
            Number of multipath components (LOS + NLOS).
            If None, drawn uniformly from [num_paths_min, num_paths_max].
        t : float
            Current simulation time in seconds.  Used for Doppler phase.

        Returns
        -------
        H : np.ndarray, shape (num_bs_antennas, num_subcarriers), complex128
            The frequency-domain channel matrix.
        """
        bs_pos = np.asarray(bs_pos, dtype=np.float64)
        ue_pos = np.asarray(ue_pos, dtype=np.float64)
        ue_vel = np.zeros(3) if ue_vel is None else np.asarray(ue_vel, dtype=np.float64)

        if num_paths is None:
            num_paths = self.rng.integers(
                self.cfg.num_paths_min, self.cfg.num_paths_max + 1
            )

        N = self.cfg.num_bs_antennas
        K = self.cfg.num_subcarriers

        # Direction vector BS -> UE
        d_vec = ue_pos - bs_pos
        d_los = np.linalg.norm(d_vec)
        if d_los < 1e-6:
            # Degenerate case: BS and UE co-located
            return np.ones((N, K), dtype=np.complex128)

        # ---- LOS path ----
        aod_los = self._azimuth_angle(d_vec)
        tau_los = d_los / SPEED_OF_LIGHT
        gain_los = self._path_gain(d_los, is_los=True)
        doppler_los = self._doppler_shift(d_vec, ue_vel)

        # ---- NLOS paths ----
        n_nlos = num_paths - 1
        aod_nlos = np.empty(n_nlos)
        tau_nlos = np.empty(n_nlos)
        gain_nlos = np.empty(n_nlos, dtype=np.complex128)
        doppler_nlos = np.empty(n_nlos)

        for i in range(n_nlos):
            # Random scatterer placed around the UE vicinity
            scatter_offset = self.rng.normal(0, d_los * 0.3, size=3)
            scatter_pos = ue_pos + scatter_offset
            d_bs_scatter = np.linalg.norm(scatter_pos - bs_pos)
            d_scatter_ue = np.linalg.norm(ue_pos - scatter_pos)
            d_total = d_bs_scatter + d_scatter_ue

            aod_nlos[i] = self._azimuth_angle(scatter_pos - bs_pos)
            tau_nlos[i] = d_total / SPEED_OF_LIGHT
            nlos_penalty_db = (
                self.cfg.nlos_gain_penalty_db
                + self.rng.uniform(-3, 3)
            )
            gain_nlos[i] = (
                self._path_gain(d_total, is_los=False)
                * 10 ** (-nlos_penalty_db / 20)
                * np.exp(1j * self.rng.uniform(0, 2 * np.pi))
            )
            # Doppler for NLOS uses BS-scatter direction
            d_vec_nlos = scatter_pos - bs_pos
            doppler_nlos[i] = self._doppler_shift(d_vec_nlos, ue_vel)

        # ---- Assemble channel matrix H(f) = sum_l  alpha_l * a(theta_l) * exp(-j2pi f tau_l) ----
        H = np.zeros((N, K), dtype=np.complex128)

        # LOS contribution
        a_los = self._steering_vector(aod_los)  # (N,)
        phase_los = gain_los * np.exp(1j * 2 * np.pi * doppler_los * t)
        freq_response_los = np.exp(
            -1j * 2 * np.pi * (self.cfg.carrier_freq + self.subcarrier_freqs) * tau_los
        )  # (K,)
        H += phase_los * np.outer(a_los, freq_response_los)

        # NLOS contributions
        for i in range(n_nlos):
            a_nlos = self._steering_vector(aod_nlos[i])
            phase_nlos = gain_nlos[i] * np.exp(1j * 2 * np.pi * doppler_nlos[i] * t)
            freq_response_nlos = np.exp(
                -1j * 2 * np.pi * (self.cfg.carrier_freq + self.subcarrier_freqs) * tau_nlos[i]
            )
            H += phase_nlos * np.outer(a_nlos, freq_response_nlos)

        return H

    def generate_channel_sequence(
        self,
        bs_pos: np.ndarray,
        ue_positions: np.ndarray,
        ue_velocities: np.ndarray,
        timestamps: np.ndarray,
        num_paths: int | None = None,
    ) -> np.ndarray:
        """
        Generate a temporal sequence of channel matrices.

        This is useful for collecting a contiguous block of channel snapshots
        that share the same multipath geometry (paths change slowly).

        Parameters
        ----------
        bs_pos : shape (3,)
        ue_positions : shape (T, 3)
        ue_velocities : shape (T, 3)
        timestamps : shape (T,)
        num_paths : int or None

        Returns
        -------
        H_seq : shape (T, num_bs_antennas, num_subcarriers), complex128
        """
        T = len(timestamps)
        N = self.cfg.num_bs_antennas
        K = self.cfg.num_subcarriers
        H_seq = np.empty((T, N, K), dtype=np.complex128)

        # Fix path count for the whole sequence so geometry is consistent
        if num_paths is None:
            num_paths = self.rng.integers(
                self.cfg.num_paths_min, self.cfg.num_paths_max + 1
            )

        # Cache scatterer offsets so NLOS geometry evolves slowly
        # (re-use same relative scatter positions, they move with UE)
        n_nlos = num_paths - 1
        scatter_offsets = [
            self.rng.normal(0, 1, size=3) for _ in range(n_nlos)
        ]
        nlos_penalties = [
            self.cfg.nlos_gain_penalty_db + self.rng.uniform(-3, 3)
            for _ in range(n_nlos)
        ]
        nlos_phases = [
            self.rng.uniform(0, 2 * np.pi)
            for _ in range(n_nlos)
        ]

        for ti in range(T):
            ue_pos = ue_positions[ti]
            ue_vel = ue_velocities[ti]
            t = timestamps[ti]

            d_vec = ue_pos - bs_pos
            d_los = np.linalg.norm(d_vec)
            if d_los < 1e-6:
                H_seq[ti] = np.ones((N, K), dtype=np.complex128)
                continue

            # LOS
            aod_los = self._azimuth_angle(d_vec)
            tau_los = d_los / SPEED_OF_LIGHT
            gain_los = self._path_gain(d_los, is_los=True)
            doppler_los = self._doppler_shift(d_vec, ue_vel)

            a_los = self._steering_vector(aod_los)
            phase_los = gain_los * np.exp(1j * 2 * np.pi * doppler_los * t)
            freq_resp_los = np.exp(
                -1j * 2 * np.pi * (self.cfg.carrier_freq + self.subcarrier_freqs) * tau_los
            )
            H = phase_los * np.outer(a_los, freq_resp_los)

            # NLOS
            # Scale scatter offsets by LOS distance so geometry is proportional
            for i in range(n_nlos):
                scatter_pos = ue_pos + scatter_offsets[i] * (d_los * 0.3)
                d_bs_scatter = np.linalg.norm(scatter_pos - bs_pos)
                d_scatter_ue = np.linalg.norm(ue_pos - scatter_pos)
                d_total = d_bs_scatter + d_scatter_ue

                aod_nlos = self._azimuth_angle(scatter_pos - bs_pos)
                tau_nlos = d_total / SPEED_OF_LIGHT
                gain_nlos = (
                    self._path_gain(d_total, is_los=False)
                    * 10 ** (-nlos_penalties[i] / 20)
                    * np.exp(1j * nlos_phases[i])
                )
                doppler_nlos = self._doppler_shift(scatter_pos - bs_pos, ue_vel)

                a_nlos = self._steering_vector(aod_nlos)
                phase_nlos = gain_nlos * np.exp(1j * 2 * np.pi * doppler_nlos * t)
                freq_resp_nlos = np.exp(
                    -1j * 2 * np.pi * (self.cfg.carrier_freq + self.subcarrier_freqs) * tau_nlos
                )
                H += phase_nlos * np.outer(a_nlos, freq_resp_nlos)

            H_seq[ti] = H

        return H_seq

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _path_gain(self, distance: float, is_los: bool) -> float:
        """
        Compute the real-valued path gain (amplitude, not power).

        Uses Friis free-space path loss plus atmospheric absorption at 28 GHz.
        """
        if distance < 1e-3:
            distance = 1e-3

        # Free-space path loss (amplitude)
        fspl_amplitude = self.wavelength / (4 * np.pi * distance)

        # Atmospheric absorption (convert dB/km to linear amplitude factor)
        atm_loss_db = self.cfg.atmospheric_absorption_db_per_km * (distance / 1000)
        atm_factor = 10 ** (-atm_loss_db / 20)

        return fspl_amplitude * atm_factor

    def _azimuth_angle(self, direction: np.ndarray) -> float:
        """
        Compute the azimuth angle (radians) of a 3-D direction vector
        projected onto the horizontal (x-y) plane.
        """
        return np.arctan2(direction[1], direction[0])

    def _steering_vector(self, azimuth: float) -> np.ndarray:
        """
        ULA array response / steering vector for a given azimuth angle.

        For a ULA along the x-axis with half-wavelength spacing:
            a_n = exp(j * 2*pi * n * d/lambda * sin(azimuth))
        """
        N = self.cfg.num_bs_antennas
        n = np.arange(N)
        return np.exp(
            1j * 2 * np.pi * self.cfg.antenna_spacing_factor * n * np.sin(azimuth)
        )

    def _doppler_shift(
        self, direction: np.ndarray, velocity: np.ndarray
    ) -> float:
        """
        Doppler frequency shift for a path along `direction` when the UE
        moves with `velocity`.

        f_d = (v . d_hat) / lambda
        """
        d_norm = np.linalg.norm(direction)
        if d_norm < 1e-9:
            return 0.0
        d_hat = direction / d_norm
        return np.dot(velocity, d_hat) / self.wavelength


# ---------------------------------------------------------------------------
# Convenience function (matches the task specification signature)
# ---------------------------------------------------------------------------
def generate_channel(
    bs_pos: np.ndarray,
    ue_pos: np.ndarray,
    num_paths: int = 4,
    num_subcarriers: int = 64,
    num_bs_antennas: int = 16,
    carrier_freq: float = 28.0e9,
    bandwidth: float = 100.0e6,
    ue_vel: np.ndarray | None = None,
    t: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """
    One-shot channel generation (convenience wrapper).

    Returns
    -------
    H : np.ndarray, shape (num_bs_antennas, num_subcarriers), complex128
    """
    cfg = ChannelConfig(
        carrier_freq=carrier_freq,
        bandwidth=bandwidth,
        num_subcarriers=num_subcarriers,
        num_bs_antennas=num_bs_antennas,
        seed=seed,
    )
    sim = ChannelSimulator(cfg)
    return sim.generate_channel(bs_pos, ue_pos, ue_vel=ue_vel, num_paths=num_paths, t=t)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Running channel_sim self-test...")
    cfg = ChannelConfig(seed=42)
    sim = ChannelSimulator(cfg)

    bs = np.array([0.0, 0.0, 10.0])
    ue = np.array([50.0, 5.0, 0.5])
    vel = np.array([15.0, 0.0, 0.0])  # ~54 km/h along x

    H = sim.generate_channel(bs, ue, ue_vel=vel, t=0.0)
    print(f"  H shape:      {H.shape}")
    print(f"  H dtype:      {H.dtype}")
    print(f"  |H| mean:     {np.abs(H).mean():.6e}")
    print(f"  |H| max:      {np.abs(H).max():.6e}")

    # Sequence test
    T = 100
    ts = np.linspace(0, 0.1, T)
    positions = np.column_stack([
        50.0 + vel[0] * ts,
        np.full(T, 5.0),
        np.full(T, 0.5),
    ])
    velocities = np.tile(vel, (T, 1))

    H_seq = sim.generate_channel_sequence(bs, positions, velocities, ts)
    print(f"  H_seq shape:  {H_seq.shape}")

    # Channel should vary smoothly in time
    deltas = np.abs(np.diff(H_seq, axis=0)).mean(axis=(1, 2))
    print(f"  Mean inter-snapshot |dH|: {deltas.mean():.6e}")
    print("Self-test passed.")
