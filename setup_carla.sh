#!/usr/bin/env bash
# =============================================================================
# setup_carla.sh
# Downloads CARLA 0.9.15, extracts it, and installs the Python API.
#
# Usage:
#   chmod +x setup_carla.sh
#   ./setup_carla.sh
#
# This script is idempotent: it skips steps that are already completed.
# =============================================================================

set -euo pipefail

CARLA_VERSION="0.9.15"
CARLA_DIR="$(cd "$(dirname "$0")" && pwd)"
CARLA_INSTALL_DIR="${CARLA_DIR}/CARLA_${CARLA_VERSION}"
CARLA_TAR="CARLA_${CARLA_VERSION}.tar.gz"
CARLA_DOWNLOAD_URL="https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_${CARLA_VERSION}.tar.gz"

echo "============================================"
echo "  CARLA ${CARLA_VERSION} Setup Script"
echo "  Install directory: ${CARLA_INSTALL_DIR}"
echo "============================================"

# ---- Step 1: Download CARLA ----
if [ -f "${CARLA_DIR}/${CARLA_TAR}" ]; then
    echo "[1/4] CARLA tarball already downloaded. Skipping."
else
    echo "[1/4] Downloading CARLA ${CARLA_VERSION}..."
    echo "       URL: ${CARLA_DOWNLOAD_URL}"
    echo "       This is ~15 GB, may take a while."
    wget -q --show-progress -O "${CARLA_DIR}/${CARLA_TAR}" "${CARLA_DOWNLOAD_URL}"
    echo "       Download complete."
fi

# ---- Step 2: Extract CARLA ----
if [ -d "${CARLA_INSTALL_DIR}" ] && [ -f "${CARLA_INSTALL_DIR}/CarlaUE4.sh" ]; then
    echo "[2/4] CARLA already extracted. Skipping."
else
    echo "[2/4] Extracting CARLA to ${CARLA_INSTALL_DIR}..."
    mkdir -p "${CARLA_INSTALL_DIR}"
    tar -xzf "${CARLA_DIR}/${CARLA_TAR}" -C "${CARLA_INSTALL_DIR}"
    echo "       Extraction complete."
fi

# ---- Step 3: Install CARLA Python API ----
echo "[3/4] Installing CARLA Python API..."

# Look for the .whl or .egg file shipped with the release
CARLA_EGG=$(find "${CARLA_INSTALL_DIR}" -name "carla-*.egg" 2>/dev/null | head -1 || true)
CARLA_WHL=$(find "${CARLA_INSTALL_DIR}" -name "carla-*.whl" 2>/dev/null | head -1 || true)

if [ -n "${CARLA_WHL}" ]; then
    echo "       Found wheel: ${CARLA_WHL}"
    pip install "${CARLA_WHL}"
elif [ -n "${CARLA_EGG}" ]; then
    echo "       Found egg: ${CARLA_EGG}"
    # For egg files, add to PYTHONPATH instead
    EASY_INSTALL_DIR=$(python3 -c "import site; print(site.getusersitepackages())")/
    mkdir -p "${EASY_INSTALL_DIR}"
    cp "${CARLA_EGG}" "${EASY_INSTALL_DIR}/"
    echo "       Copied egg to ${EASY_INSTALL_DIR}"
    echo "       You may also install via pip from PyPI:"
    echo "         pip install carla==${CARLA_VERSION}"
else
    echo "       No .whl or .egg found in release. Installing from PyPI..."
    pip install carla==${CARLA_VERSION}
fi

# ---- Step 4: Install other Python dependencies ----
echo "[4/4] Installing Python dependencies..."
pip install -r "${CARLA_DIR}/requirements.txt"

echo ""
echo "============================================"
echo "  Setup complete!"
echo ""
echo "  CARLA location: ${CARLA_INSTALL_DIR}"
echo ""
echo "  Next steps:"
echo "    1. Launch CARLA headless:  ./run_carla.sh"
echo "    2. Collect data:           python3 collect_data.py"
echo "============================================"
