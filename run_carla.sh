#!/usr/bin/env bash
# =============================================================================
# run_carla.sh
# Launches the CARLA simulator in headless (offscreen) mode.
#
# Usage:
#   chmod +x run_carla.sh
#   ./run_carla.sh              # default: GPU 0, port 2000
#   ./run_carla.sh --gpu 1      # use GPU 1
#   ./run_carla.sh --port 3000  # use port 3000
#   ./run_carla.sh --low        # lower quality for faster simulation
#
# The server runs in the foreground. Press Ctrl+C to stop.
# =============================================================================

set -euo pipefail

CARLA_DIR="$(cd "$(dirname "$0")" && pwd)"
CARLA_VERSION="0.9.15"
CARLA_ROOT="${CARLA_DIR}/CARLA_${CARLA_VERSION}"
CARLA_EXEC="${CARLA_ROOT}/CarlaUE4.sh"

# ---- Defaults ----
GPU_ID=0
PORT=2000
QUALITY="Epic"
EXTRA_ARGS=""

# ---- Parse arguments ----
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --port)
            PORT="$2"
            shift 2
            ;;
        --low)
            QUALITY="Low"
            shift
            ;;
        --help|-h)
            echo "Usage: $0 [--gpu N] [--port N] [--low]"
            echo ""
            echo "  --gpu N    GPU device index (default: 0)"
            echo "  --port N   CARLA world port (default: 2000)"
            echo "  --low      Use Low quality for faster simulation"
            exit 0
            ;;
        *)
            EXTRA_ARGS="${EXTRA_ARGS} $1"
            shift
            ;;
    esac
done

# ---- Verify CARLA installation ----
if [ ! -f "${CARLA_EXEC}" ]; then
    echo "ERROR: CARLA executable not found at ${CARLA_EXEC}"
    echo "       Run ./setup_carla.sh first."
    exit 1
fi

echo "============================================"
echo "  CARLA ${CARLA_VERSION} - Headless Mode"
echo "  GPU:  ${GPU_ID}"
echo "  Port: ${PORT}"
echo "  Quality: ${QUALITY}"
echo "============================================"

# ---- Set GPU via CUDA_VISIBLE_DEVICES ----
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

# ---- Set SDL to offscreen (no window system) ----
export SDL_VIDEODRIVER=offscreen
export SDL_HINT_CUDA_DEVICE="${GPU_ID}"

# ---- Launch CARLA headless ----
# -RenderOffScreen : headless rendering (no display required)
# -carla-rpc-port  : set the RPC port
# -quality-level   : Epic or Low
# -nosound         : disable audio
exec "${CARLA_EXEC}" \
    -RenderOffScreen \
    -carla-rpc-port="${PORT}" \
    -quality-level="${QUALITY}" \
    -nosound \
    ${EXTRA_ARGS}
