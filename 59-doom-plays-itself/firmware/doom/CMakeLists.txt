cmake_minimum_required(VERSION 3.16)
# PrBoom on an ESP32-S3 N16R8, picture on a 128x64 I2C OLED. Engine: arkadijs/esp32-doom via Viteckpl/Doomek (GPL-2.0-or-later).
set(COMPONENTS esptool_py esp_psram main prboom-esp32-compat prboom standin arena)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(doom)
