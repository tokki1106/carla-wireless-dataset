#!/usr/bin/env bash
set -euo pipefail
BLENDER_DIR="$(cd "$(dirname "$0")" && pwd)/blender"
BLENDER_URL="https://download.blender.org/release/Blender4.2/blender-4.2.0-linux-x64.tar.xz"

if [ -f "$BLENDER_DIR/blender" ]; then
    echo "Blender already installed"
    exit 0
fi

echo "Downloading Blender 4.2..."
mkdir -p "$BLENDER_DIR"
wget -q --show-progress -O /tmp/blender.tar.xz "$BLENDER_URL"
echo "Extracting..."
tar -xf /tmp/blender.tar.xz -C "$BLENDER_DIR" --strip-components=1
rm /tmp/blender.tar.xz
echo "Done: $($BLENDER_DIR/blender --version | head -1)"
