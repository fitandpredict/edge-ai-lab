# 36 · Google's Official Tiny AI vs Mine, on a $5 ESP32

Google's TensorFlow Lite Micro `person_detection` example (Espressif's port) raced against `espdet_pico`, the person
detector trained in episode 33, on the same ESP32-S3 (N16R8, 240 MHz) and the same 60 test frames. Hands-off: every
frame is sent to the board over USB; nothing goes through its camera. Full numbers: [RESULTS.md](RESULTS.md).

| | Right (of 60) | Per picture on the ESP32-S3 |
|---|---|---|
| Google person_detection, ESP-NN on, arena in internal RAM | 48 | 49.3 ms |
| same, arena in PSRAM (the example's default) | 48 | 53.3 ms |
| same, ESP-NN off | 48 | 3,210 ms |
| espdet_pico person (episode 33) | 57 (59 on 320×240 frames) | 131–133 ms |

## What's here

- `firmware/pd_bench/`: ESP-IDF v5.4 app. Google's model + op list, every stage timed, inject mode (episode 33's
  protocol: `'i'`, then `'J'` + 4-byte little-endian length + a JPEG), arena internal ↔ PSRAM (`'a'`), preview (`'p'`).
  Needs [espressif/esp-tflite-micro](https://github.com/espressif/esp-tflite-micro) @ `3d0b461` cloned next to
  `firmware/` (see `main/idf_component.yml`).
  `idf.py build` = ESP-NN on; `idf.py -B build_ref -D SDKCONFIG=sdkconfig_ref -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.ref" build` = off.
- `firmware/stock_cli_patch/`: the only two changes to Google's example for its no-camera CLI mode on a USB-only board
  (`#define CLI_ONLY_INFERENCE 1`, console on USB-Serial/JTAG). Then `detect_image 0`…`9` in `idf.py monitor`.
- `tools/feed_pd.py` (send the 60 frames, log scores), `tools/score_pd.py` (score them like episode 33),
  `tools/mac_pd.py` (the same model on a laptop with LiteRT), `tools/fix_quant_dim.py` (desktop LiteRT refuses the
  untouched model: "quantized_dimension must be in range [0, 1). Was 3" on 14 tensors; this zeroes that field, laptop only).
- `results/`: every run as JSON lines, plus the serial log of the 10 built-in pictures and LiteRT's error.

Test frames and labels: episode 33's `stock/` folder (12 free Pexels clips, Pexels License; YOLO11x reference labels).
Point `STOCK=/path/to/stock` at it if it isn't at `../33-chip-spots-people/stock`.

## Licences

The model and `person_detect_model_data.cc` come from Google's example (Apache-2.0), as does esp-tflite-micro.
espdet_pico is Espressif's esp-detection (AGPL-3.0); it isn't copied here, see episode 33.
