# CARLA-Wireless: Multimodal Wireless Channel Prediction Dataset

A complete data generation pipeline for multimodal wireless channel prediction research, combining **CARLA** simulator, **Blender** 3D modeling, and **NVIDIA Sionna** ray-tracing.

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

## References

- Mao et al., "Multimodal-Wireless: A Large-Scale Dataset for Sensing and Communication," arXiv:2511.03220
- Alikhani et al., "LWM-Temporal: Sparse Spatio-Temporal Attention for Wireless Channel Representation Learning," arXiv:2603.10024
- CARLA Simulator: https://carla.org
- NVIDIA Sionna: https://nvlabs.github.io/sionna/

## Dataset Access

The generated dataset (several GB) is available upon request.

## License

MIT License
