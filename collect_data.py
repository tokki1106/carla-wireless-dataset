#!/usr/bin/env python3
"""
collect_data.py
===============
CARLA-based data collection pipeline for wireless channel prediction research.

This script:
  1. Connects to a running CARLA server (headless).
  2. Loads a highway-style map (Town04 by default).
  3. Places a base station (BS) with an RGB camera overlooking the road.
  4. Spawns traffic using CARLA's Traffic Manager.
  5. Designates one vehicle as the user equipment (UE).
  6. Runs synchronous simulation at 1--2 ms fixed timestep, collecting:
       - RGB images from the BS camera   (at IMAGE_CAPTURE_INTERVAL)
       - Vehicle positions & velocities   (every timestep)
       - Simulated mmWave OFDM channel H  (every timestep)
  7. Saves everything to disk in an organized directory tree.

Usage
-----
    # Make sure CARLA is running (./run_carla.sh)
    python3 collect_data.py [OPTIONS]

    Options (see argparse at the bottom):
      --host, --port        CARLA connection
      --map                 Town04 | Town06 | ...
      --steps               number of simulation steps to collect
      --scenario-id         name for output directory
      --delta-t             simulation timestep in seconds (0.001 or 0.002)
      --image-interval      capture image every N steps (e.g. 50 = 50 ms @1ms)
      --num-vehicles        total vehicles to spawn
      --seed                random seed for reproducibility

Directory layout produced:
    dataset/
      scenario_XXX/
        images/           frame_NNNNNN.png
        channels/         channel_NNNNNN.npy   (complex, Nt x K)
        positions/        positions_NNNNNN.npy  ([x, y, z])
        velocities/       velocities_NNNNNN.npy ([vx, vy, vz])
        metadata.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import signal
import logging
from pathlib import Path
from datetime import datetime

import numpy as np

# ---- CARLA import (graceful fallback) ----
try:
    import carla
except ImportError:
    # If the carla package is not installed, try adding the egg to sys.path
    _carla_egg = list(Path(__file__).resolve().parent.glob("CARLA_*/PythonAPI/**/*.egg"))
    if _carla_egg:
        sys.path.insert(0, str(_carla_egg[0]))
        import carla
    else:
        print(
            "ERROR: Cannot import the `carla` Python module.\n"
            "       Run ./setup_carla.sh first, or install via `pip install carla`."
        )
        sys.exit(1)

# Always use geometric model during CARLA collection (lightweight, no GPU)
# Sionna ray-tracing is applied as post-processing via postprocess_sionna.py
from channel_sim import ChannelSimulator, ChannelConfig
CHANNEL_BACKEND = "geometric"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("collect_data")

# ---------------------------------------------------------------------------
# Global flag for graceful shutdown
# ---------------------------------------------------------------------------
_shutdown_requested = False


def _handle_signal(signum, frame):
    global _shutdown_requested
    log.warning("Shutdown requested (signal %d). Finishing current step...", signum)
    _shutdown_requested = True


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)

# ===========================================================================
#  Configuration dataclass
# ===========================================================================

class ScenarioConfig:
    """Container for all scenario parameters, also serialized to metadata.json."""

    def __init__(self, args: argparse.Namespace):
        # Connection
        self.host: str = args.host
        self.port: int = args.port

        # Simulation
        self.map_name: str = args.map
        self.delta_t: float = args.delta_t
        self.num_steps: int = args.steps
        self.seed: int = args.seed
        self.scenario_id: str = args.scenario_id

        # Scene
        self.num_vehicles: int = args.num_vehicles
        self.image_interval: int = args.image_interval

        # Base station
        self.bs_position: list = args.bs_position  # [x, y, z]
        self.bs_camera_pitch: float = args.bs_camera_pitch  # degrees
        self.bs_camera_yaw: float = args.bs_camera_yaw
        self.camera_width: int = args.camera_width
        self.camera_height: int = args.camera_height
        self.camera_fov: float = args.camera_fov

        # Channel model
        self.carrier_freq: float = 28.0e9
        self.bandwidth: float = 100.0e6
        self.num_subcarriers: int = 64
        self.num_bs_antennas: int = 16
        self.num_ue_antennas: int = 1
        self.num_paths_min: int = 3
        self.num_paths_max: int = 5

        # Output
        self.output_root: str = args.output_dir

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# ===========================================================================
#  Helper: image callback
# ===========================================================================

class ImageBuffer:
    """Thread-safe single-slot buffer for the most recent camera image."""

    def __init__(self):
        self._image: np.ndarray | None = None
        self._frame: int = -1

    def callback(self, carla_image):
        """CARLA sensor callback -- runs on the sensor thread."""
        array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
        array = array.reshape((carla_image.height, carla_image.width, 4))  # BGRA
        self._image = array[:, :, :3][:, :, ::-1].copy()  # convert to RGB
        self._frame = carla_image.frame

    def get(self) -> tuple[np.ndarray | None, int]:
        return self._image, self._frame


# ===========================================================================
#  Main pipeline
# ===========================================================================

def find_highway_spawn_points(world, bs_pos_np: np.ndarray, max_dist: float = 200.0):
    """
    Return spawn points that are roughly on the highway near the BS,
    sorted by distance to BS.
    """
    spawn_points = world.get_map().get_spawn_points()
    nearby = []
    for sp in spawn_points:
        loc = sp.location
        sp_np = np.array([loc.x, loc.y, loc.z])
        dist = np.linalg.norm(sp_np[:2] - bs_pos_np[:2])
        if dist < max_dist:
            nearby.append((dist, sp))
    nearby.sort(key=lambda x: x[0])
    return [sp for _, sp in nearby]


def spawn_vehicles(world, client, spawn_points, num_vehicles, seed):
    """Spawn vehicles at the given spawn points and return their actor handles."""
    bp_lib = world.get_blueprint_library()
    vehicle_bps = bp_lib.filter("vehicle.*")

    # Filter to common cars (no bikes/trucks for simplicity)
    car_bps = [
        bp for bp in vehicle_bps
        if int(bp.get_attribute("number_of_wheels")) == 4
    ]
    if not car_bps:
        car_bps = list(vehicle_bps)

    rng = np.random.default_rng(seed)
    actors = []
    used = set()

    for i in range(min(num_vehicles, len(spawn_points))):
        if i in used:
            continue
        bp = car_bps[rng.integers(0, len(car_bps))]
        if bp.has_attribute("color"):
            colors = bp.get_attribute("color").recommended_values
            bp.set_attribute("color", colors[rng.integers(0, len(colors))])
        bp.set_attribute("role_name", "autopilot")

        actor = world.try_spawn_actor(bp, spawn_points[i])
        if actor is not None:
            actors.append(actor)
            used.add(i)

    return actors


def setup_traffic_manager(client, vehicles, port=8100):
    """Configure CARLA Traffic Manager for the spawned vehicles."""
    tm = client.get_trafficmanager(port)
    tm.set_global_distance_to_leading_vehicle(2.5)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(42)

    for v in vehicles:
        v.set_autopilot(True, port)
        tm.auto_lane_change(v, True)
        # Vary desired speed a bit
        tm.vehicle_percentage_speed_difference(v, np.random.uniform(-20, 10))

    return tm


def attach_bs_camera(world, cfg: ScenarioConfig) -> tuple:
    """
    Spawn an RGB camera at the base station location and return
    (camera_actor, image_buffer).
    """
    bp_lib = world.get_blueprint_library()
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(cfg.camera_width))
    cam_bp.set_attribute("image_size_y", str(cfg.camera_height))
    cam_bp.set_attribute("fov", str(cfg.camera_fov))
    # Disable motion blur for clean frames
    cam_bp.set_attribute("motion_blur_intensity", "0.0")

    # Camera transform at BS position, looking down at the road
    cam_transform = carla.Transform(
        carla.Location(x=cfg.bs_position[0], y=cfg.bs_position[1], z=cfg.bs_position[2]),
        carla.Rotation(pitch=cfg.bs_camera_pitch, yaw=cfg.bs_camera_yaw, roll=0.0),
    )
    camera = world.spawn_actor(cam_bp, cam_transform)
    buf = ImageBuffer()
    camera.listen(buf.callback)
    return camera, buf


def save_image(image_rgb: np.ndarray, path: str):
    """Save an RGB numpy array as PNG using PIL."""
    from PIL import Image
    img = Image.fromarray(image_rgb)
    img.save(path)


def run_collection(cfg: ScenarioConfig):
    """Main data collection loop."""

    global _shutdown_requested

    # ---- Output directories ----
    scenario_dir = os.path.join(cfg.output_root, cfg.scenario_id)
    dirs = {
        "images": os.path.join(scenario_dir, "images"),
        "channels": os.path.join(scenario_dir, "channels"),
        "positions": os.path.join(scenario_dir, "positions"),
        "velocities": os.path.join(scenario_dir, "velocities"),
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # ---- Connect to CARLA ----
    log.info("Connecting to CARLA at %s:%d ...", cfg.host, cfg.port)
    client = carla.Client(cfg.host, cfg.port)
    client.set_timeout(120.0)
    log.info("Connected.  Server version: %s", client.get_server_version())

    # ---- Load map ----
    current_map = client.get_world().get_map().name
    target_map = cfg.map_name
    if target_map in current_map:
        log.info("Map %s already loaded, reusing.", target_map)
        world = client.get_world()
    else:
        log.info("Loading map: %s (this may take a while)...", target_map)
        world = client.load_world(target_map)

    # ---- Synchronous mode + fixed timestep ----
    settings = world.get_settings()
    original_settings = world.get_settings()  # save to restore later
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.delta_t
    settings.no_rendering_mode = False  # we need rendering for the camera
    world.apply_settings(settings)
    log.info("Synchronous mode ON, delta_t = %.4f s", cfg.delta_t)

    # ---- Weather (clear for good camera images) ----
    weather = carla.WeatherParameters.ClearNoon
    world.set_weather(weather)

    # ---- Base station camera ----
    bs_pos_np = np.array(cfg.bs_position, dtype=np.float64)
    camera, img_buf = attach_bs_camera(world, cfg)
    log.info("BS camera spawned at [%.1f, %.1f, %.1f]", *cfg.bs_position)

    # ---- Spawn vehicles ----
    spawn_points = find_highway_spawn_points(world, bs_pos_np, max_dist=250.0)
    if not spawn_points:
        # Fallback: use all spawn points
        log.warning("No nearby spawn points found; using all map spawn points.")
        spawn_points = world.get_map().get_spawn_points()

    vehicles = spawn_vehicles(world, client, spawn_points, cfg.num_vehicles, cfg.seed)
    log.info("Spawned %d vehicles (requested %d)", len(vehicles), cfg.num_vehicles)

    if len(vehicles) == 0:
        log.error("No vehicles spawned. Exiting.")
        camera.destroy()
        world.apply_settings(original_settings)
        return

    # Designate the first vehicle as UE
    ue_vehicle = vehicles[0]
    # UE vehicle designated
    log.info("UE vehicle: id=%d  type=%s", ue_vehicle.id, ue_vehicle.type_id)

    # ---- Traffic Manager ----
    tm = setup_traffic_manager(client, vehicles, port=8100)

    # ---- Channel simulator ----
    if CHANNEL_BACKEND == "sionna":
        ch_cfg = ChannelConfig(
            carrier_freq=cfg.carrier_freq,
            bandwidth=cfg.bandwidth,
            num_subcarriers=cfg.num_subcarriers,
            num_bs_antennas=cfg.num_bs_antennas,
            num_ue_antennas=cfg.num_ue_antennas,
        )
    else:
        ch_cfg = ChannelConfig(
            carrier_freq=cfg.carrier_freq,
            bandwidth=cfg.bandwidth,
            num_subcarriers=cfg.num_subcarriers,
            num_bs_antennas=cfg.num_bs_antennas,
            num_ue_antennas=cfg.num_ue_antennas,
            num_paths_min=cfg.num_paths_min,
            num_paths_max=cfg.num_paths_max,
            seed=cfg.seed,
        )
    ch_sim = ChannelSimulator(ch_cfg)
    log.info("Channel simulator [%s] initialized (fc=%.0f GHz, BW=%.0f MHz, Nt=%d, K=%d)",
             CHANNEL_BACKEND, cfg.carrier_freq / 1e9, cfg.bandwidth / 1e6,
             cfg.num_bs_antennas, cfg.num_subcarriers)

    # ---- Warm-up: let the simulation settle ----
    log.info("Warming up (50 ticks)...")
    for _ in range(50):
        world.tick()

    # ---- Collection loop ----
    log.info("Starting data collection: %d steps, image every %d steps",
             cfg.num_steps, cfg.image_interval)

    image_count = 0
    step_count = 0
    collection_start = time.time()

    # Track all vehicles' positions for potential multi-UE extension
    all_positions_log = []
    all_velocities_log = []

    try:
        for step in range(cfg.num_steps):
            if _shutdown_requested:
                log.info("Shutdown requested at step %d.", step)
                break

            # Advance simulation by one tick
            world.tick()
            sim_time = step * cfg.delta_t

            # ---- Get UE state ----
            ue_transform = ue_vehicle.get_transform()
            ue_velocity = ue_vehicle.get_velocity()

            ue_pos = np.array([
                ue_transform.location.x,
                ue_transform.location.y,
                ue_transform.location.z,
            ])
            ue_vel = np.array([
                ue_velocity.x,
                ue_velocity.y,
                ue_velocity.z,
            ])

            # ---- Skip stationary UE (speed < 0.5 m/s) ----
            ue_speed = np.linalg.norm(ue_vel)
            if ue_speed < 0.5:
                continue

            # ---- Save UE position & velocity ----
            pos_path = os.path.join(dirs["positions"], f"positions_{step_count:06d}.npy")
            vel_path = os.path.join(dirs["velocities"], f"velocities_{step_count:06d}.npy")
            np.save(pos_path, ue_pos)
            np.save(vel_path, ue_vel)

            # ---- Save ALL vehicle positions at keyframes (for Sionna scene) ----
            if step_count % cfg.image_interval == 0:
                all_veh_pos = []
                for v in vehicles:
                    try:
                        vt = v.get_transform()
                        all_veh_pos.append([vt.location.x, vt.location.y, vt.location.z, vt.rotation.yaw])
                    except Exception:
                        pass
                if all_veh_pos:
                    veh_dir = os.path.join(scenario_dir, "vehicles_all")
                    os.makedirs(veh_dir, exist_ok=True)
                    np.save(os.path.join(veh_dir, f"vehicles_{step_count:06d}.npy"), np.array(all_veh_pos))

            # ---- Generate channel matrix ----
            H = ch_sim.generate_channel(
                bs_pos=bs_pos_np,
                ue_pos=ue_pos,
                ue_vel=ue_vel,
                t=sim_time,
            )
            ch_path = os.path.join(dirs["channels"], f"channel_{step_count:06d}.npy")
            np.save(ch_path, H)

            # ---- Capture image at lower rate ----
            if step_count % cfg.image_interval == 0:
                img, frame = img_buf.get()
                if img is not None:
                    img_path = os.path.join(dirs["images"], f"frame_{step_count:06d}.png")
                    save_image(img, img_path)
                    image_count += 1

            step_count += 1

            # Progress log every 1000 steps
            if step > 0 and step % 1000 == 0:
                elapsed = time.time() - collection_start
                rate = step / elapsed
                log.info(
                    "  step %d / %d  (%.1f steps/s)  images=%d  UE=[%.1f, %.1f, %.1f]  |v|=%.1f m/s",
                    step, cfg.num_steps, rate, image_count,
                    ue_pos[0], ue_pos[1], ue_pos[2],
                    np.linalg.norm(ue_vel),
                )

    except Exception:
        log.exception("Error during collection loop")
    finally:
        # ---- Cleanup ----
        elapsed = time.time() - collection_start
        log.info("Collection finished: %d steps in %.1f s (%.1f steps/s)",
                 step_count, elapsed, step_count / max(elapsed, 1e-6))
        log.info("Images saved: %d", image_count)

        log.info("Cleaning up actors...")
        camera.stop()
        camera.destroy()

        # Disable autopilot before destroying
        for v in vehicles:
            try:
                v.set_autopilot(False, 8100)
            except Exception:
                pass

        client.apply_batch([carla.command.DestroyActor(v) for v in vehicles])

        # Restore original settings
        world.apply_settings(original_settings)
        log.info("Original world settings restored.")

    # ---- Save metadata ----
    metadata = cfg.to_dict()
    metadata.update({
        "steps_collected": step_count,
        "images_collected": image_count,
        "collection_time_s": elapsed,
        "timestamp": datetime.now().isoformat(),
        "ue_vehicle_type": ue_vehicle.type_id,
        "carla_version": client.get_server_version(),
        "weather": "ClearNoon",
        "channel_shape": [cfg.num_bs_antennas, cfg.num_subcarriers],
        "channel_dtype": "complex128",
        "notes": (
            "Channel files contain H matrices of shape (Nt, K) in complex128. "
            "Position files contain [x, y, z] in metres (CARLA world frame). "
            "Velocity files contain [vx, vy, vz] in m/s. "
            "Images are RGB PNGs from the BS camera."
        ),
    })
    meta_path = os.path.join(scenario_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    log.info("Metadata written to %s", meta_path)
    log.info("Dataset directory: %s", scenario_dir)


# ===========================================================================
#  Default BS positions for supported maps
# ===========================================================================

# These are reasonable "cell tower beside the highway" positions.
# Adjust as needed after inspecting the map in spectator mode.
DEFAULT_BS_POSITIONS = {
    # Town04: highway runs roughly along x-axis near y ~ -10
    "Town04": [10.0, -20.0, 10.0],
    # Town06: large map with long highway
    "Town06": [50.0, -10.0, 10.0],
    # Fallback
    "default": [0.0, -15.0, 10.0],
}

DEFAULT_BS_CAMERA_YAW = {
    "Town04": 0.0,     # look along +x (direction of traffic)
    "Town06": 0.0,
    "default": 0.0,
}


# ===========================================================================
#  CLI
# ===========================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CARLA data collection for wireless channel prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Connection
    p.add_argument("--host", type=str, default="localhost", help="CARLA server host")
    p.add_argument("--port", type=int, default=2000, help="CARLA server port")

    # Simulation
    p.add_argument("--map", type=str, default="Town04", help="CARLA map name")
    p.add_argument("--steps", type=int, default=5000,
                   help="Number of simulation steps to collect")
    p.add_argument("--delta-t", type=float, default=0.002,
                   help="Simulation timestep in seconds (0.001 or 0.002)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--scenario-id", type=str, default="scenario_001",
                   help="Scenario directory name")

    # Scene
    p.add_argument("--num-vehicles", type=int, default=30,
                   help="Number of traffic vehicles to spawn")
    p.add_argument("--image-interval", type=int, default=50,
                   help="Capture BS camera image every N steps (e.g. 50 = 100ms @2ms)")

    # Base station
    p.add_argument("--bs-position", type=float, nargs=3, default=None,
                   help="BS position [x y z] in metres. If omitted, a map-specific default is used.")
    p.add_argument("--bs-camera-pitch", type=float, default=-25.0,
                   help="BS camera pitch in degrees (negative = look down)")
    p.add_argument("--bs-camera-yaw", type=float, default=None,
                   help="BS camera yaw in degrees. If omitted, map default is used.")
    p.add_argument("--camera-width", type=int, default=1280, help="Camera image width")
    p.add_argument("--camera-height", type=int, default=720, help="Camera image height")
    p.add_argument("--camera-fov", type=float, default=90.0, help="Camera FOV in degrees")

    # Output
    p.add_argument("--output-dir", type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"),
                   help="Root output directory")

    args = p.parse_args()

    # Apply map-specific defaults
    if args.bs_position is None:
        args.bs_position = DEFAULT_BS_POSITIONS.get(
            args.map, DEFAULT_BS_POSITIONS["default"]
        )
    if args.bs_camera_yaw is None:
        args.bs_camera_yaw = DEFAULT_BS_CAMERA_YAW.get(
            args.map, DEFAULT_BS_CAMERA_YAW["default"]
        )

    return args


def main():
    args = parse_args()
    cfg = ScenarioConfig(args)

    log.info("=" * 60)
    log.info("  CARLA Data Collection Pipeline")
    log.info("  Map:        %s", cfg.map_name)
    log.info("  Timestep:   %.4f s  (%.0f Hz)", cfg.delta_t, 1.0 / cfg.delta_t)
    log.info("  Steps:      %d  (%.2f s of sim time)", cfg.num_steps, cfg.num_steps * cfg.delta_t)
    log.info("  Vehicles:   %d", cfg.num_vehicles)
    log.info("  Images:     every %d steps (%.1f Hz)", cfg.image_interval,
             1.0 / (cfg.image_interval * cfg.delta_t))
    log.info("  Scenario:   %s", cfg.scenario_id)
    log.info("  Output:     %s", cfg.output_root)
    log.info("=" * 60)

    run_collection(cfg)


if __name__ == "__main__":
    main()
