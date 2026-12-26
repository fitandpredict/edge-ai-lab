#!/bin/zsh
# Compile the ESP32-S3 (N16R8) firmware into firmware/out/
cd "${0:h}/firmware"
arduino-cli compile --jobs 6 --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,FlashMode=qio,PartitionScheme=app3M_fat9M_16MB,CDCOnBoot=cdc" --build-property "compiler.cpp.extra_flags=-O2" --output-dir out worm_usb
