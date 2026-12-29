#!/bin/bash
# Fetches the parts that aren't ours, at the exact versions used in the video:
#   the Doom engine (PrBoom) from github.com/Viteckpl/Doomek, plus our nine lines in patches/prboom.patch
#   ESP-NN's plain C code from github.com/espressif/esp-nn, for the Mac version only (the board's build fetches its own)
set -e
cd "$(dirname "$0")"
C=firmware/doom/components
rm -rf third_party "$C/prboom" "$C/prboom-wad-tables"

fetch() {                                  # folder, address, commit
  git init -q "third_party/$1"
  git -C "third_party/$1" fetch -q --depth 1 "$2" "$3"
  git -C "third_party/$1" -c advice.detachedHead=false checkout -q FETCH_HEAD
}
fetch Doomek https://github.com/Viteckpl/Doomek cec8f13e36c3e8b0cbc28cc44bf8a26c7ba124d8
fetch esp-nn https://github.com/espressif/esp-nn 9f16d67ff3fd238976f39904f8afcd8f6a1f43f6

cp -R third_party/Doomek/firmware/components/prboom third_party/Doomek/firmware/components/prboom-wad-tables "$C/"
patch -s -p1 -d "$C" < patches/prboom.patch
mkdir -p wad
echo "Done. Now put doom1.wad and prboom-plus.wad in wad/ (see README.md)."
