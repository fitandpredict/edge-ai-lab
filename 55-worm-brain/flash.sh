#!/bin/zsh
# Flash the worm to an ESP32-S3 N16R8. Overwrites the program on the board. usage: ./flash.sh /dev/cu.usbmodemXXXX
set -e
[[ -n "$1" ]] || { echo "usage: $0 PORT"; exit 2; }
cd "${0:h}/firmware/out"
E=(~/Library/Arduino15/packages/esp32/tools/esptool_py/*/esptool(N[-1]))
B=(~/Library/Arduino15/packages/esp32/hardware/esp32/*/tools/partitions/boot_app0.bin(N[-1]))
[[ -n "$E" && -n "$B" ]] || { echo "esptool or boot_app0.bin not found"; exit 1; }
[[ "$1" == --check ]] && { echo "tools ok: $E $B"; exit 0; }
$E --chip esp32s3 --port "$1" flash-id | tee /dev/stderr | grep -q "16MB" || { echo "Not a 16 MB board: stopping."; exit 1; }
O=worm_usb.ino
$E --chip esp32s3 --port "$1" --baud 921600 write-flash 0x0 $O.bootloader.bin 0x8000 $O.partitions.bin 0xe000 $B 0x10000 $O.bin
