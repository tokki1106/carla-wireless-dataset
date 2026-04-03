#!/usr/bin/env python3
"""
collect_final.py — Final Pipeline
==================================
Phase 1: CARLA sequential collection (8 scenarios, positions + images)
Phase 2: Blender material assignment → Sionna XML
Phase 3: Sionna ray-tracing on 4 GPUs parallel (2 scenarios per GPU)

Specs (aligned with Multimodal-Wireless + LWM-Temporal):
  - 28 GHz, 1×16 ULA TX/RX
  - 1024 subcarriers, 120kHz spacing (122.88 MHz BW)
  - Ray-trace at 100Hz (10ms), Doppler interpolate to 500Hz (2ms)
  - max_depth=1 (LOS + 1st order reflection)
  - ITU materials: concrete, brick, metal, marble, glass, ground
  - Vehicle scatterers updated every ray-trace frame
  - Stationary UE skipped (speed < 0.5 m/s)
  - BS on building walls (realistic placement)
"""

import subprocess, sys, os, json, time, shutil
import numpy as np
from pathlib import Path
from multiprocessing import Process

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset_final")
SCENE_DIR = os.path.join(BASE_DIR, "sionna_scene_final")
BLENDER = os.path.join(BASE_DIR, "blender", "blender")

SIM_STEPS = 50000       # CARLA sim steps (enough for ~5000 moving frames after skip)
DELTA_T = 0.002         # 2ms
IMAGE_INTERVAL = 5      # every 5 steps = 10ms (matches ray-trace rate)
NUM_VEHICLES = 40

# Channel params
CARRIER_FREQ = 28e9
NUM_SC = 1024
SC_SPACING = 120e3      # 120 kHz (5G NR)
BANDWIDTH = NUM_SC * SC_SPACING  # 122.88 MHz
NUM_BS_ANT = 16
NUM_UE_ANT = 1          # single antenna UE (mobile device)
MAX_DEPTH = 1           # LOS + 1st order reflection (same as paper)
RAY_SAMPLES = int(1e6)

# 8 scenarios: BS on building walls/sidewalks, realistic urban deployment
# BS height 6-8m (wall-mounted) or 10-12m (rooftop small cell)
SCENARIOS = [
    {"name": "sc01", "desc": "E-W street, BS on building wall (east)",
     "carla_bs": [5, 38, 7], "pitch": -15, "yaw": 180, "seed": 42},
    {"name": "sc02", "desc": "E-W street, BS on building wall (west)",
     "carla_bs": [-75, 38, 7], "pitch": -15, "yaw": 180, "seed": 101},
    {"name": "sc03", "desc": "N-S road, BS on building corner (east)",
     "carla_bs": [112, 35, 7], "pitch": -15, "yaw": -90, "seed": 202},
    {"name": "sc04", "desc": "SW junction, BS on building facade",
     "carla_bs": [-50, -30, 7], "pitch": -18, "yaw": 45, "seed": 303},
    {"name": "sc05", "desc": "NW coastal, BS on building wall",
     "carla_bs": [-85, 35, 7], "pitch": -15, "yaw": 135, "seed": 404},
    {"name": "sc06", "desc": "Center junction, BS on sidewalk pole",
     "carla_bs": [-43, 8, 6], "pitch": -15, "yaw": 90, "seed": 505},
    {"name": "sc07", "desc": "Southern boulevard, BS on building wall",
     "carla_bs": [5, -50, 7], "pitch": -15, "yaw": 0, "seed": 606},
    {"name": "sc08", "desc": "E-W street, BS on rooftop (elevated)",
     "carla_bs": [5, 38, 12], "pitch": -22, "yaw": 180, "seed": 707},
]


# =====================================================================
# Phase 1: CARLA sequential collection
# =====================================================================
def phase1_carla():
    print("\n" + "="*60)
    print("  Phase 1: CARLA Collection (8 scenarios, sequential)")
    print("="*60)

    # Export geometry + Blender for each scenario area
    for sc in SCENARIOS:
        bs = sc["carla_bs"]
        out = os.path.join(SCENE_DIR, sc["name"])
        print(f"\n  [{sc['name']}] Geometry export...")
        subprocess.run([sys.executable, "export_carla_geometry.py",
                        "--output", out, "--center-x", str(bs[0]),
                        "--center-y", str(bs[1]), "--radius", "80"],
                       capture_output=True)

        # Blender
        sionna_out = os.path.join(SCENE_DIR, f"{sc['name']}_sionna")
        subprocess.run([BLENDER, "--background", "--python", "blender_to_sionna.py",
                        "--", "--input", out, "--output", sionna_out,
                        "--scene-name", sc["name"]], capture_output=True)

        # Rewrite XML for Sionna
        _rewrite_xml(sionna_out, sc["name"])
        print(f"    Scene ready: {sionna_out}/{sc['name']}.xml")

    # Collect positions/images from CARLA
    for i, sc in enumerate(SCENARIOS):
        bs = sc["carla_bs"]
        print(f"\n  [{i+1}/8] {sc['name']}: {sc['desc']}")
        cmd = [
            sys.executable, "collect_data.py",
            "--map", "Town10HD_Opt",
            "--steps", str(SIM_STEPS),
            "--delta-t", str(DELTA_T),
            "--image-interval", str(IMAGE_INTERVAL),
            "--num-vehicles", str(NUM_VEHICLES),
            "--scenario-id", sc["name"],
            "--seed", str(sc["seed"]),
            "--bs-position", str(bs[0]), str(bs[1]), str(bs[2]),
            "--bs-camera-pitch", str(sc["pitch"]),
            "--bs-camera-yaw", str(sc["yaw"]),
            "--camera-fov", "110",
            "--output-dir", DATASET_DIR,
        ]
        t0 = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        # Show last lines
        for line in (result.stdout + result.stderr).strip().split('\n')[-3:]:
            print(f"    {line}")
        n_ch = len(list(Path(DATASET_DIR, sc["name"], "channels").glob("*.npy"))) if Path(DATASET_DIR, sc["name"], "channels").exists() else 0
        print(f"    {n_ch} frames collected in {elapsed/60:.1f}min")


def _rewrite_xml(scene_dir, scene_name):
    meshes_dir = os.path.join(scene_dir, "meshes")
    if not os.path.exists(meshes_dir):
        return
    mesh_files = sorted(os.listdir(meshes_dir))
    mat_map = {0: ("concrete", "buildings"), 1: ("concrete", "roads"),
               2: ("concrete", "sidewalks"), 3: ("brick", "walls"),
               4: ("metal", "fences"), 5: ("concrete", "ground")}

    xml = '<scene version="2.1.0">\n\n'
    for mat in ["concrete", "metal", "brick", "marble"]:
        xml += f'  <bsdf type="itu-radio-material" id="{mat}">\n'
        xml += f'    <string name="type" value="{mat}"/>\n'
        xml += f'    <float name="thickness" value="0.1"/>\n'
        xml += f'  </bsdf>\n\n'

    for i, mf in enumerate(mesh_files):
        mn, desc = mat_map.get(i, ("concrete", f"obj_{i}"))
        xml += f'  <shape type="ply" id="mesh-{desc}-itu_{mn}">\n'
        xml += f'    <string name="filename" value="meshes/{mf}"/>\n'
        xml += f'    <ref id="{mn}" name="bsdf"/>\n'
        xml += f'  </shape>\n'

    xml += '\n</scene>\n'
    with open(os.path.join(scene_dir, f"{scene_name}.xml"), 'w') as f:
        f.write(xml)


# =====================================================================
# Phase 2: Sionna ray-tracing (4 GPU parallel)
# =====================================================================
def sionna_worker(scenarios_batch, gpu_id):
    """Run Sionna ray-tracing for a batch of scenarios on a specific GPU."""
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    from sionna.rt import load_scene, Transmitter, Receiver, PlanarArray, PathSolver

    solver = PathSolver()

    for sc in scenarios_batch:
        name = sc["name"]
        scene_xml = os.path.join(SCENE_DIR, f"{name}_sionna", f"{name}.xml")
        scenario_dir = os.path.join(DATASET_DIR, name)

        if not os.path.exists(scene_xml):
            print(f"  GPU{gpu_id} [{name}]: no scene XML, skip")
            continue

        pos_dir = Path(scenario_dir) / "positions"
        vel_dir = Path(scenario_dir) / "velocities"
        ch_dir = Path(scenario_dir) / "channels"
        ofdm_dir = Path(scenario_dir) / "ofdm"
        ad_dir = Path(scenario_dir) / "angle_delay"
        cir_dir = Path(scenario_dir) / "cir"
        veh_dir = Path(scenario_dir) / "vehicles_all"

        for d in [ofdm_dir, ad_dir, cir_dir]:
            d.mkdir(parents=True, exist_ok=True)

        pos_files = sorted(pos_dir.glob("positions_*.npy"))
        n_frames = len(pos_files)
        if n_frames == 0:
            print(f"  GPU{gpu_id} [{name}]: no data, skip")
            continue

        print(f"  GPU{gpu_id} [{name}]: {n_frames} frames, loading scene...")

        # Load scene + materials
        s = load_scene(scene_xml)
        for mat_name, mat in s.radio_materials.items():
            if 'concrete' in mat_name:
                mat.relative_permittivity = 5.24; mat.conductivity = 0.58
            elif 'brick' in mat_name:
                mat.relative_permittivity = 3.75; mat.conductivity = 0.12
            elif 'metal' in mat_name:
                mat.conductivity = 1e7
            elif 'marble' in mat_name:
                mat.relative_permittivity = 6.0; mat.conductivity = 0.25
            mat.scattering_coefficient = 0.3

        s.tx_array = PlanarArray(num_rows=1, num_cols=NUM_BS_ANT,
                                  vertical_spacing=0.5, horizontal_spacing=0.5,
                                  pattern="dipole", polarization="V")
        s.rx_array = PlanarArray(num_rows=1, num_cols=NUM_UE_ANT,
                                  vertical_spacing=0.5, horizontal_spacing=0.5,
                                  pattern="dipole", polarization="V")
        s.frequency = CARRIER_FREQ

        carla_bs = np.array(sc["carla_bs"], dtype=np.float64)
        bs_sionna = (float(carla_bs[0]), float(-carla_bs[1]), float(carla_bs[2]))

        # Load all positions/velocities
        all_pos = np.array([np.load(pos_dir / f"positions_{i:06d}.npy") for i in range(n_frames)])
        all_vel = np.array([np.load(vel_dir / f"velocities_{i:06d}.npy") for i in range(n_frames)])

        # Ray-trace frames (every IMAGE_INTERVAL = 10ms)
        # Since collect_data skips stationary and indexes by step_count,
        # and image_interval=5 (every 5 saved frames = 10ms), ray-trace at those
        rt_interval = IMAGE_INTERVAL  # every 5 frames = 10ms
        rt_frames = list(range(0, n_frames, rt_interval))
        keyframe_cirs = {}

        print(f"  GPU{gpu_id} [{name}]: ray-tracing {len(rt_frames)} frames...")
        t0 = time.time()

        for ii, kf in enumerate(rt_frames):
            ue_pos = all_pos[kf]
            ue_sionna = (float(ue_pos[0]), float(-ue_pos[1]), 1.5)

            try: s.remove("bs")
            except: pass
            try: s.remove("ue")
            except: pass

            # Add vehicle scatterers if available
            _update_vehicles(s, veh_dir, kf)

            tx = Transmitter(name="bs", position=bs_sionna, orientation=(0, 0, 0))
            s.add(tx)
            rx = Receiver(name="ue", position=ue_sionna, orientation=(0, 0, 0))
            s.add(rx)

            paths = solver(scene=s, max_depth=MAX_DEPTH, samples_per_src=RAY_SAMPLES)
            a_list, tau_list = paths.cir()
            a = a_list[0].numpy().squeeze()
            tau = tau_list[0].numpy().squeeze()

            if a.ndim == 0 or tau.size == 0:
                a = np.zeros((NUM_BS_ANT, 1), dtype=complex)
                tau = np.array([0.0])
            # Ensure a is (N_tx, M) — squeeze out batch/rx dims
            while a.ndim > 2:
                a = a.squeeze(0) if a.shape[0] == 1 else a.reshape(a.shape[0], -1)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            # Take TX antennas × paths
            if a.shape[0] != NUM_BS_ANT and a.shape[1] == NUM_BS_ANT:
                a = a.T  # swap if transposed

            keyframe_cirs[kf] = {
                'a': a.astype(np.complex128),
                'tau': tau.astype(np.float64),
            }

            # Save CIR for this ray-trace frame
            np.savez_compressed(cir_dir / f"cir_{kf:06d}.npz",
                                a=a, tau=tau)

            if (ii + 1) % 100 == 0 or ii == 0:
                rate = (ii + 1) / (time.time() - t0)
                print(f"    GPU{gpu_id} [{name}] [{ii+1}/{len(rt_frames)}] "
                      f"paths={tau.shape[0]}, {rate:.1f}fr/s")

        rt_time = time.time() - t0
        print(f"  GPU{gpu_id} [{name}]: ray-trace done {rt_time/60:.1f}min")

        # Doppler interpolation for all frames
        print(f"  GPU{gpu_id} [{name}]: Doppler interpolation...")
        freqs = (np.arange(NUM_SC) - NUM_SC / 2) * SC_SPACING
        wavelength = 3e8 / CARRIER_FREQ
        t0 = time.time()

        for step in range(n_frames):
            kf_idx = min((step // rt_interval) * rt_interval, rt_frames[-1])
            dt = (step - kf_idx) * DELTA_T

            cir = keyframe_cirs[kf_idx]
            a, tau = cir['a'], cir['tau']
            n_paths = tau.shape[0]

            # Doppler
            d_vec = all_pos[kf_idx] - carla_bs
            d_hat = d_vec / max(np.linalg.norm(d_vec), 1e-6)
            f_d = np.dot(all_vel[kf_idx], d_hat) / wavelength

            rng = np.random.RandomState(int(abs(step * 17 + dt * 1e6)) % (2**31))
            doppler = f_d * (1.0 + 0.3 * rng.randn(n_paths))
            a_ev = a * np.exp(1j * 2 * np.pi * doppler[np.newaxis, :] * dt)

            # OFDM channel: H(f_k) = sum_m A_m * exp(-j2pi f_k tau_m)
            phase = np.exp(-1j * 2 * np.pi * np.outer(tau, freqs))
            H = (a_ev @ phase).astype(np.complex128)

            # Save OFDM channel
            np.save(ofdm_dir / f"ofdm_{step:06d}.npy", H)

            # Overwrite geometric channel with OFDM
            np.save(ch_dir / f"channel_{step:06d}.npy", H)

            # Angle-delay matrix (32x32 for LWM-Temporal compatibility)
            # Zero-pad antenna dim from 16→32, take first 32 delay taps from IFFT
            H_pad = np.zeros((32, NUM_SC), dtype=np.complex128)
            H_pad[:H.shape[0], :] = H
            h_ad_full = np.fft.fftshift(np.fft.fft(H_pad, axis=0), axes=0)  # (32, 1024) beamspace
            h_ad_delay = np.fft.ifft(h_ad_full, axis=1)[:, :32]  # (32, 32) angle-delay
            np.save(ad_dir / f"ad_{step:06d}.npy", h_ad_delay.astype(np.complex64))

            if (step + 1) % 2000 == 0:
                print(f"    GPU{gpu_id} [{name}] interp [{step+1}/{n_frames}]")

        interp_time = time.time() - t0
        print(f"  GPU{gpu_id} [{name}]: interp done {interp_time:.0f}s, total {(rt_time+interp_time)/60:.1f}min")

        # Update metadata
        meta_path = os.path.join(scenario_dir, "metadata.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        meta.update({
            'channel_backend': 'sionna_carla_blender_raytracing',
            'pipeline': 'CARLA→Blender→Sionna',
            'carrier_freq_hz': CARRIER_FREQ,
            'bandwidth_hz': BANDWIDTH,
            'num_subcarriers': NUM_SC,
            'subcarrier_spacing_hz': SC_SPACING,
            'num_bs_antennas': NUM_BS_ANT,
            'num_ue_antennas': NUM_UE_ANT,
            'max_depth': MAX_DEPTH,
            'ray_samples': RAY_SAMPLES,
            'materials': 'ITU concrete/brick/metal/marble at 28GHz',
            'rt_interval_frames': rt_interval,
            'doppler_interpolated': True,
            'gpu_id': gpu_id,
        })
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2, default=str)


_vehicle_shapes = []

def _update_vehicles(scene, veh_dir, frame_idx):
    """Add/update vehicle metal scatterers in scene for this frame."""
    global _vehicle_shapes
    from sionna.rt import load_mesh
    import struct

    for vname in _vehicle_shapes:
        try: scene.remove(vname)
        except: pass
    _vehicle_shapes.clear()

    veh_file = veh_dir / f"vehicles_{frame_idx:06d}.npy"
    if not veh_file.exists():
        return

    veh_data = np.load(veh_file)
    for vi, (vx, vy, vz, vyaw) in enumerate(veh_data[:20]):  # limit to 20 vehicles
        vname = f"veh_{vi:02d}"
        ply_path = str(veh_dir / f"_tmp_{vname}.ply")

        cx, cy, cz = float(vx), float(-vy), float(vz) + 0.75
        ex, ey, ez = 2.25, 0.9, 0.75

        verts = [(cx+dx, cy+dy, cz+dz) for dx in [-ex, ex] for dy in [-ey, ey] for dz in [-ez, ez]]
        faces = [(0,2,3),(0,3,1),(4,5,7),(4,7,6),(0,1,5),(0,5,4),(2,6,7),(2,7,3),(0,4,6),(0,6,2),(1,3,7),(1,7,5)]

        with open(ply_path, 'wb') as f:
            hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex 8\n"
                   f"property float x\nproperty float y\nproperty float z\n"
                   f"element face 12\nproperty list uchar int vertex_indices\nend_header\n")
            f.write(hdr.encode())
            for v in verts:
                f.write(struct.pack('<fff', *v))
            for face in faces:
                f.write(struct.pack('<Biii', 3, *face))

        try:
            mesh = load_mesh(ply_path)
            scene.add(mesh, name=vname, radio_material="metal")
            _vehicle_shapes.append(vname)
        except:
            pass
        try: os.remove(ply_path)
        except: pass


def phase2_sionna_parallel():
    print("\n" + "="*60)
    print("  Phase 2: Sionna Ray-Tracing (4 GPU parallel)")
    print("="*60)

    # Split 8 scenarios across 4 GPUs (2 each)
    gpu_assignments = [
        (SCENARIOS[0:2], 0),
        (SCENARIOS[2:4], 1),
        (SCENARIOS[4:6], 2),
        (SCENARIOS[6:8], 3),
    ]

    processes = []
    for batch, gpu_id in gpu_assignments:
        names = [s["name"] for s in batch]
        print(f"  GPU {gpu_id}: {names}")
        p = Process(target=sionna_worker, args=(batch, gpu_id))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("\n  All Sionna workers complete.")


def main():
    os.makedirs(DATASET_DIR, exist_ok=True)

    print("="*60)
    print("  Final Dataset Pipeline")
    print("  CARLA → Blender → Sionna (4 GPU parallel)")
    print(f"  8 scenarios, 28GHz, 1×16 ULA, {NUM_SC} subcarriers")
    print("="*60)

    phase1_carla()
    phase2_sionna_parallel()

    print("\n" + "="*60)
    print("  DATASET COMPLETE")
    print("="*60)
    for sc in SCENARIOS:
        d = Path(DATASET_DIR) / sc["name"]
        n_ofdm = len(list((d / "ofdm").glob("*.npy"))) if (d / "ofdm").exists() else 0
        n_img = len(list((d / "images").glob("*.png"))) if (d / "images").exists() else 0
        n_cir = len(list((d / "cir").glob("*.npz"))) if (d / "cir").exists() else 0
        print(f"  {sc['name']}: {n_ofdm} OFDM, {n_cir} CIR, {n_img} images — {sc['desc']}")


if __name__ == "__main__":
    main()
