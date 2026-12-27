#!/usr/bin/env bash
# Put both brains on the ESP32-S3:  tools/flash.sh   (after sim/export_brains.py)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-$(ls /dev/cu.usbmodem* 2>/dev/null | head -1 || true)}
[ -n "$PORT" ] || { echo "Chip not found: plug the ESP32-S3 in over USB"; exit 1; }
FQBN='esp32:esp32:esp32s3:USBMode=hwcdc,CDCOnBoot=cdc,CPUFreq=240,FlashMode=qio,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,PSRAM=opi'
BUILD=${TMPDIR:-/tmp}/tag_brains
arduino-cli compile --fqbn "$FQBN" --build-path "$BUILD" firmware/tag_brains | tail -2
arduino-cli upload --fqbn "$FQBN" --input-dir "$BUILD" -p "$PORT" firmware/tag_brains
