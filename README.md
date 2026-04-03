# CARLA-Wireless: Multimodal Wireless Channel Prediction Dataset

A complete data generation pipeline for multimodal wireless channel prediction research, combining **CARLA** simulator, **Blender** 3D modeling, and **NVIDIA Sionna** ray-tracing.

## Example Outputs

### Pipeline: CARLA Scene + Sionna Ray-Traced Channel
![Pipeline Output](assets/pipeline_output.png)
*Top-left: BS camera view from CARLA. Top-right: Ray-traced OFDM channel magnitude. Bottom-left: Beam pattern with peak AoD. Bottom-right: Angle-delay profile showing multipath structure.*

### Pipeline Steps: CARLA -> Blender -> Sionna
![Pipeline Steps](assets/pipeline_steps.png)
*Step 1: CARLA captures the urban scene. Step 2: Blender assigns ITU radio materials (concrete, brick, metal, marble) at 28GHz. Step 3: Sionna computes ray-traced CIR with material-aware reflections.*

### 8 Scenario Camera Views
![Scenarios](assets/scenarios_overview.png)
*Diverse BS placements across CARLA Town10HD: straight roads, junctions, coastal areas, elevated rooftop.*

## Overview

This pipeline generates high-fidelity wireless channel datasets with synchronized multi-modal data:
- **Channel (CIR + OFDM)**: Sionna ray-traced channels with ITU 28GHz materials
- **RGB Images**: BS camera views of the road and vehicles
- **Position/Velocity**: UE trajectory data
- **Angle-Delay Matrices**: LWM-Temporal compatible format

### Pipeline Architecture

```
CARLA Simulator          Blender 4.2              NVIDIA Sionna
───────────────         ──────────────           ──────────────
Scenario execution  →   Static scene import  →   Scene loading
Sensor data capture     Material assignment      Ray-tracing (28GHz)
Vehicle positions       Dynamic actor placement  CIR computation
RGB camera images       Mitsuba XML export       Doppler interpolation
                                                 OFDM channel synthesis
```

### Key Specifications

| Parameter | Value |
|-----------|-------|
| Carrier Frequency | 28 GHz (mmWave) |
| Bandwidth | 122.88 MHz (1024 x 120kHz) |
| Subcarrier Spacing | 120 kHz (5G NR) |
| TX Antenna | 1x16 ULA (BS) |
| RX Antenna | Single antenna (UE) |
| Ray-tracing | Sionna, max_depth=1 (LOS + 1st reflection) |
| Sampling Rate | 500 Hz (2ms channel interval) |
| Ray-trace Rate | 100 Hz (10ms), Doppler interpolation between |
| Materials | ITU-R P.2040: concrete, brick, metal, marble |
| Vehicle Scattering | Metal reflectors updated per ray-trace frame |
| Map | CARLA Town10HD |

## Installation

### Prerequisites

- Ubuntu 20.04+
- NVIDIA GPU (RTX 3090/4090 recommended)
- Python 3.10+

### Setup

```bash
# 1. Clone this repo
git clone https://github.com/YOUR_USERNAME/carla-wireless-dataset.git
cd carla-wireless-dataset

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download and setup CARLA 0.9.15
bash setup_carla.sh

# 4. Download Blender 4.2 (headless)
bash setup_blender.sh

# 5. Install Sionna
pip install sionna
```

### Environment

```bash
# Required for Sionna on some systems
export LD_PRELOAD=$CONDA_PREFIX/lib/libstdc++.so.6
```

## Usage

### Quick Start

```bash
# 1. Start CARLA server (headless)
./run_carla.sh

# 2. Run full pipeline (CARLA -> Blender -> Sionna)
python collect_final.py
```

### Step-by-Step

```bash
# Step 1: Export CARLA geometry to OBJ
python export_carla_geometry.py --output scene_export --center-x 0 --center-y 20 --radius 100

# Step 2: Blender material assignment -> Mitsuba XML
./blender/blender --background --python blender_to_sionna.py -- \
    --input scene_export --output sionna_scene --scene-name town10hd

# Step 3: CARLA data collection (positions, images)
python collect_data.py --map Town10HD_Opt --steps 50000 --delta-t 0.002 \
    --bs-position 5 38 7 --scenario-id sc01 --seed 42

# Step 4: Sionna ray-tracing + Doppler interpolation
python postprocess_sionna.py --scenario dataset_final/sc01 --gpu 0
```

## Dataset Format

```
dataset_final/
  sc01/
    ofdm/              # H(f): (16, 1024) complex128, 2ms interval
    cir/               # {a: complex gains, tau: delays} per ray-trace frame
    angle_delay/       # (32, 32) complex64, LWM-Temporal compatible
    images/            # BS camera RGB 1280x720, 10ms interval
    positions/         # UE [x, y, z]
    velocities/        # UE [vx, vy, vz]
    vehicles_all/      # All vehicle positions per keyframe
    metadata.json
  sc02/ ... sc08/
```

## Channel Prediction Models

```bash
# Channel-only prediction
python train.py --data-dir dataset_final/sc01 dataset_final/sc02 \
    --mode channel_only --epochs 30 -K 32 -P 1

# Multimodal prediction (Depth-pretrained image encoder)
python train.py --data-dir dataset_final/sc01 dataset_final/sc02 \
    --mode multimodal --image-encoder-type depth --epochs 30
```

## Scenarios

| # | Description | BS Position | Features |
|---|-------------|-------------|----------|
| sc01 | E-W street, building wall | (5, 38, 7) | Urban canyon |
| sc02 | E-W street, west section | (-75, 38, 7) | Different segment |
| sc03 | N-S road, building corner | (112, 35, 7) | Perpendicular road |
| sc04 | SW junction, building facade | (-50, -30, 7) | Intersection |
| sc05 | NW coastal, building wall | (-85, 35, 7) | Open environment |
| sc06 | Center junction, sidewalk | (-43, 8, 6) | Dense urban |
| sc07 | Southern boulevard | (5, -50, 7) | Wide road |
| sc08 | E-W street, rooftop BS | (5, 38, 12) | Height variation |

## Agent Execution Prompts

Copy-paste these prompts to have an AI coding agent (Claude Code, Cursor, Copilot, etc.) execute each pipeline stage.

### Prompt 1: Environment Setup

```
You are setting up the CARLA-Wireless dataset pipeline. Do the following in order:

1. Install Python dependencies: `pip install -r requirements.txt`
2. Install CARLA 0.9.15: `bash setup_carla.sh`
3. Install Blender 4.2: `bash setup_blender.sh`
4. Install Sionna: `pip install sionna`
5. Verify CARLA: launch `./run_carla.sh` in background, then run:
   `python -c "import carla; c=carla.Client('localhost',2000); c.set_timeout(30); print('OK:', c.get_server_version())"`
6. Verify Sionna: `python -c "import sionna; print('Sionna', sionna.__version__)"`
7. Verify Blender: `./blender/blender --version`

Report success/failure for each step.
```

### Prompt 2: Data Collection (CARLA + Blender + Sionna)

```
You are generating the CARLA-Wireless dataset. The environment is already set up.

1. Make sure CARLA server is running: `./run_carla.sh` (headless, background)
2. Run the full pipeline: `python collect_final.py`
   This executes:
   - Phase 1: Export CARLA Town10HD geometry as OBJ per scenario area
   - Phase 2: Blender assigns ITU 28GHz radio materials and exports Mitsuba XML
   - Phase 3: CARLA collects positions, images, velocities (8 scenarios, sequential)
   - Phase 4: Sionna ray-traces channels using the exported scenes (can use multiple GPUs)
3. Monitor progress by checking: `ls dataset_final/sc*/ofdm/ | wc -l` per scenario
4. When complete, verify each scenario has matching counts in ofdm/, images/, positions/
5. Report total frames collected per scenario and overall dataset size.

Key parameters:
- 8 scenarios in CARLA Town10HD
- 28 GHz, 1x16 ULA, 1024 subcarriers (120kHz spacing)
- Ray-trace at 100Hz, Doppler interpolate to 500Hz (2ms)
- Stationary UE frames are automatically skipped
- BS is placed near building walls (6-8m height)

If Sionna crashes during Phase 4 (OOM), run scenarios sequentially:
`CUDA_VISIBLE_DEVICES=0 python -c "from collect_final import sionna_worker, SCENARIOS; sionna_worker([SCENARIOS[i]], 0)"` for each i.
```

### Prompt 3: Train Channel Prediction Model

```
You are training a channel prediction model on the CARLA-Wireless dataset.

Dataset is at: dataset_final/sc01 through dataset_final/sc08
Each scenario contains: ofdm/ (OFDM channels), images/ (RGB), positions/, velocities/

1. Train channel-only baseline (all 8 scenarios):
   python train.py \
     --data-dir dataset_final/sc01 dataset_final/sc02 dataset_final/sc03 \
                dataset_final/sc04 dataset_final/sc05 dataset_final/sc06 \
                dataset_final/sc07 dataset_final/sc08 \
     --mode channel_only --epochs 30 --batch-size 64 \
     -K 32 -P 1 --delta-t 0.002 --device cuda:0 \
     --run-name baseline_channel_only

2. Train multimodal model with depth-pretrained image encoder:
   python train.py \
     --data-dir dataset_final/sc01 dataset_final/sc02 dataset_final/sc03 \
                dataset_final/sc04 dataset_final/sc05 dataset_final/sc06 \
                dataset_final/sc07 dataset_final/sc08 \
     --mode multimodal --image-encoder-type depth \
     --epochs 30 --batch-size 32 \
     -K 32 -P 1 --delta-t 0.002 --device cuda:1 \
     --run-name multimodal_depth

3. Evaluate across prediction horizons:
   python evaluate.py --data-dir dataset_final/sc01 \
     --compare-modes --checkpoint-dir checkpoints/ \
     --horizons 1 5 10 20 50

4. Report: Test NMSE (dB), Cosine Similarity for each model.
   Compare channel_only vs multimodal_depth.

Model architecture:
- ChannelEncoder: Transformer (2 layers, 4 heads) over K=32 past channels
- ImageEncoder: MiDaS depth estimation backbone (frozen) + CNN feature extractor
- Fusion: Cross-attention (image queries, channel keys/values)
- PredictionHead: MLP -> predicted H(f) at t+P

Channels are (16, 1024) complex, normalized per-element.
Stationary frames (speed < 0.5 m/s) are filtered in the dataloader.
```

### Prompt 4: Visualize Channels

```
You are creating channel visualizations for the CARLA-Wireless dataset.

1. Open and run: channel_visualization.ipynb
   - Set SCENARIO = 'dataset_final/sc01'
   - This generates: channel snapshots, beam patterns, angle-delay profiles,
     ray geometry, temporal evolution plots

2. For the web visualization:
   - Preprocess data: generate web/data/channel_data.json from a scenario
   - Start server: cd web && python app.py --port 8888
   - Access at: http://localhost:8888/channel
   - Features: interactive timeline, top-down ray geometry, beam pattern, BS camera view

3. Key plots to generate:
   - Channel power vs time (shows fast fading at 2ms resolution)
   - Beam waterfall (AoD evolution over time)
   - Angle-delay profile at specific timesteps
   - Channel autocorrelation (coherence time estimation)
   - Side-by-side: BS camera image + channel heatmap + beam pattern
```

### Prompt 5: Add New Scenario

```
You are adding a custom scenario to the CARLA-Wireless dataset.

1. Find a good BS location in CARLA Town10HD:
   python -c "
   import carla; c=carla.Client('localhost',2000); c.set_timeout(30)
   w=c.get_world(); spawns=w.get_map().get_spawn_points()
   import numpy as np
   for s in spawns[:20]: print(f'({s.location.x:.0f}, {s.location.y:.0f}, {s.location.z:.0f})')
   "

2. Test the camera view at your chosen BS position:
   - Place a camera, spawn vehicles, capture a test image
   - Verify: road is visible, vehicles are visible, BS height is realistic (6-8m)

3. Add to collect_final.py SCENARIOS list:
   {"name": "sc_new", "desc": "Your description",
    "carla_bs": [x, y, z], "pitch": -15, "yaw": angle, "seed": N}

4. Run geometry export + Blender for the new area:
   python export_carla_geometry.py --output sionna_scene_final/sc_new --center-x X --center-y Y --radius 80
   ./blender/blender --background --python blender_to_sionna.py -- --input sionna_scene_final/sc_new --output sionna_scene_final/sc_new_sionna --scene-name sc_new

5. Collect CARLA data:
   python collect_data.py --map Town10HD_Opt --steps 50000 --bs-position X Y Z --scenario-id sc_new --seed N --output-dir dataset_final

6. Run Sionna post-processing:
   CUDA_VISIBLE_DEVICES=0 python -c "from collect_final import sionna_worker, SCENARIOS; ..."
```

## References

- Mao et al., "Multimodal-Wireless: A Large-Scale Dataset for Sensing and Communication," arXiv:2511.03220
- Alikhani et al., "LWM-Temporal: Sparse Spatio-Temporal Attention for Wireless Channel Representation Learning," arXiv:2603.10024
- CARLA Simulator: https://carla.org
- NVIDIA Sionna: https://nvlabs.github.io/sionna/

## Dataset Access

The generated dataset (several GB) is available upon request.

## License

MIT License
