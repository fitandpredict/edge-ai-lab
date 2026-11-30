# Episode 36 results: Google's person_detection vs our espdet_pico, same chip

Board: Chip, ESP32-S3 (rev v0.2) N16R8, 240 MHz, OV3660 on ESP32-S3-EYE pins, `/dev/cu.usbmodem1101`.
ESP-IDF v5.4.4 (GCC esp-14.2.0), esp-tflite-micro @ 3d0b461 (vendored), Google's 2019 int8 model (300,568 B).
All timings `esp_timer` on the board. Raw: `results/*.jsonl`, `results/*.serial.log`. Run 29 Nov 2026, ~23:30 PKT.

## Google's sample, untouched (`firmware/stock_person_detection`)

- Builds for esp32s3 with **no edits** and prints on Chip's USB port (USB-Serial/JTAG is its secondary console).
- Detects the OV3660 ("Mismatch PID=0x3660" from the OV3640 probe, then "Detected OV3660 camera").
- Loop rate with the camera: **301 frames in ~19 s ≈ 16 fps** (`results/stock_boot.serial.log`).
- 45 s walk-in test: person score **42–48 % the whole time** (`results/stock_walkin.json`). Not a model result: the
  camera was delivering black frames (below).

## Camera saw black (29 Nov): live tests dropped

- pd_bench preview, Google's view (96×96 greyscale from the sensor): every pixel 18–20.
- pd_bench crop view (320×240 greyscale): same, 18–22.
- **Ep 33's known-good colour firmware (`detect_cam`, RGB565 VGA) also gives a black frame** (mean 18.0, std 0.2;
  `results/scene_check_rgb.jpg`). So it's the scene or the hardware (lens covered, lights off, loose ribbon), not
  greyscale mode or Google's code. **Decision 29 Nov (user): no live testing on the desk.** Everything goes in over USB (inject mode) or uses the
  sample's own built-in pictures. The camera fault was not investigated further.

## The rematch: ep 33's 60 stock frames, injected over USB (camera off)

Same frames, same YOLO11x labels as ep 33 (`33-chip-spots-people/code/stock/`). Chip decodes the 640×480 JPEG,
takes the centre 480×480 square, box-averages to 96×96 greyscale. Threshold 0.5 (the model's own argmax), fixed
before the run.

| Model on Chip | Noticed right | False alarms | Missed | Where is the person? | Network per frame |
|---|---|---|---|---|---|
| **Google person_detection** (2019, 96×96 grey), ESP-NN on, arena internal | **48/60 (80 %)** | 3 | 9 | can't say (classifier) | **49.3 ms** |
| same, arena in PSRAM (the sample's own default) | 48/60 | 3 | 9 | — | 53.3 ms |
| same, **ESP-NN off** (TFLite Micro reference kernels) | 48/60 | 3 | 9 | — | **3,210 ms** |
| ep 33: espdet_pico person (ours), 640×480 frames | 57/60 (95 %) | 2 | 1 | boxes, recall 0.95 | 133 ms (detect, incl. pre/post) |
| ep 33: espdet_pico person (ours), 320×240 frames | 59/60 (98 %) | 1 | 0 | boxes, recall 0.98 | 131 ms |
| ep 33: YOLO11n 640 (80 classes) | 60/60 | 0 | 0 | boxes, recall 0.98 | 28.7 s |

Per-kernel split (median, ESP-NN on): conv 28.1 ms + depthwise 20.6 ms + pool 0.07 ms ≈ the whole 49.3 ms.
ESP-NN off: conv 2,706 ms + depthwise 504 ms. Conv got 96× faster, depthwise 24×.
Chip-side prep (JPEG decode + greyscale + resize) 14.3 ms; on the live camera it's 3–6 ms.

**Headlines**
- Google's model is **2.7× faster** than ours (49 vs 131–133 ms) and **wrong on 12 of 60 frames vs our 1–3**.
- **ESP-NN: 65× on Chip** (3,210 → 49.3 ms), identical answers on all 60 frames. Espressif's README says
  2,300 → 54 ms (42×). Our 54-ish only appears with the arena in PSRAM (53.3 ms); internal RAM is 8 % faster.
  Our "off" is slower than theirs (3.2 s vs 2.3 s): different compiler/IDF/flags; not investigated.
- Its mistakes are coin flips: 9 of the 12 wrong frames score between 0.37 and 0.62. Empty-office clip `4139630`
  fooled it 3 times (0.50–0.62).

## Mac cross-check (LiteRT/XNNPACK, `tools/mac_pd.py`)

51/60 on the Mac vs 48/60 on Chip: median |Chip − Mac| person score 0.008, max 0.13. The 3 frames that flip all
sit near 0.5 (different JPEG decoders: PIL vs esp32-camera's). Chip's number is the one we use.
Desktop LiteRT refuses the untouched model ("quantized_dimension must be in range [0, 1). Was 3", 14 tensors, counted in `results/litert_refuses.log`; 13 in an earlier note was a miscount from truncated output);
`tools/fix_quant_dim.py` zeroes that field (14 tensors) for the Mac only.

## Memory

Arena actually used: **120,984 B** of the 163,840 B the sample reserves (internal), 120,996 B in PSRAM.
Free internal heap after both arenas + camera driver: 107,307 B.

## Google's demo on its own 10 built-in pictures (`firmware/stock_cli`)

The sample's documented no-camera mode: `#define CLI_ONLY_INFERENCE 1` (README) plus the console on USB
(`CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG=y`, Chip has no other port). Command `detect_image N`. Log:
`results/stock_cli.serial.log`; pictures as PNG: `results/google_samples/`.

| Picture (README's description) | Person score | Right? |
|---|---|---|
| 0 a person | 95 % | ✓ |
| 1 a dog | 35 % | ✓ |
| 2 a person | 95 % | ✓ |
| 3 a monkey | **76 %** | ✗ calls it a person |
| 4 a person | 93 % | ✓ |
| 5 a cat | 11 % | ✓ |
| 6 a person (not in focus) | 88 % | ✓ |
| 7 portrait of a person (a baroque royal portrait, a painting) | **12 %** | ✗ misses |
| 8 a person | 95 % | ✓ |
| 9 a person | 82 % | ✓ |

**8/10 on Google's own pictures. Every one: invoke 53 ms, 55–56 ms including the CLI** (conv 29 + depthwise 22).
That's Espressif's "54 ms", reproduced with the sample's default PSRAM arena.
⚠ For the video: pictures 0, 2, 4, 8, 9 are recognisable real people (likely public figures) and 3 has a
Shutterstock watermark. Don't show them. Picture 7 is a public-domain painting; dog/cat sources unknown: redraw.

## The walk-through: ep 33's four real-time clips (live74, 576 frames), both models

Same frames ep 33 fed espdet_pico (`33-chip-spots-people/code/results/live74_person.jsonl`, conf 0.25); Google's:
`results/google_pd_live74.jsonl` (thr 0.5). These clips have no reference labels; the walk-through is checked by eye
(`results/walkthrough_check.png`).

| Clip | Frames | Google says person | Ours finds a person | They agree |
|---|---|---|---|---|
| 4251333 man at a laptop | 59 | 59 | 59 | 59 |
| 5977455 two colleagues walking | 189 | 175 | 189 | 175 |
| **7614413 man walks through the room** | 78 | **1** | **26** | 53 |
| 7694274 walking, bending, sitting | 250 | 185 | 238 | 197 |

7614413 frame by frame (G = Google says person, O = ours boxes a person):
```
G .......................G......................................................
O ........OOOOOOOOOOOOOOOOOOOOOO..O...........O.........O............O..........
```
Ours tracks him for 22 straight frames as he crosses. Google's person score stays 0.07–0.20 while he's in the
middle of its 96×96 view, climbs to 0.38–0.52 as he gets close, and passes 0.5 on **one** frame.
Ours' 5 isolated O's after he leaves need an eye check (false alarms or him at the edge) before the video uses them.
