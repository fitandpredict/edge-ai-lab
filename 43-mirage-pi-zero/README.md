# 43 · I Gave a $15 Computer 22 MB Eyes. It Thinks This Dog Is a Cow

Cactus Mirage, a 22 MB vision model, on a Raspberry Pi Zero 2 W, fully offline. One pass describes the photo,
boxes and outlines every object and reads text. This folder has the script that ran it on the Pi, every result
it logged, the hand scores on the 20 desk photos from episode 34, and the demo page used to film the results.

## Run it
**The Pi** (Raspberry Pi OS 64-bit, Python 3.13 in a venv):
```bash
python3 -m venv ~/mirage/.venv
~/mirage/.venv/bin/pip install -U cactus-compute      # 4.3.1 here
CACTUS_TELEMETRY=0 ~/mirage/.venv/bin/python pi/run_mirage.py out.jsonl photo1.jpg photo2.jpg ...
```
The first `cactus.Mirage()` downloads the linux-arm64 engine and the weights from Hugging Face. On my Pi, pip and
that download kept stalling over Wi-Fi, so I downloaded on a laptop instead and copied the files across:
```bash
# laptop: aarch64 wheels for the Pi's Python
pip download cactus-compute --platform manylinux2014_aarch64 --python-version 3.13 --only-binary=:all: -d wheels-pi
# Pi: install from those files, then point Cactus at the engine and weights you copied (checked against the
# SHA-256 pins in the cactus package)
~/mirage/.venv/bin/pip install --no-index --find-links wheels-pi cactus-compute
export CACTUS_LIB_PATH=~/mirage/models/libcactus.so CACTUS_MIRAGE_WEIGHTS=~/mirage/models/mirage.cact HF_HUB_OFFLINE=1
```
Each line of `out.jsonl` has the time, peak RAM (ru_maxrss: the engine runs in-process), CPU temperature and the
full result (objects with box, score and polygon mask; text; the reasoning line).

**Draw the results:** `python pi/overlay.py out.jsonl PHOTO_ROOT out_dir/` (Pillow) draws boxes, masks, labels
and read text over each photo, plus a contact sheet.

**The demo page:** `python demo_ui/build_data.py` packs the results in `results/` and their photos into
`demo_ui/data.js` + `demo_ui/img/` (photos: `showcase/SOURCES.txt` for the stock ones, `../34-pi-zero-sees/photos`
for the desk ones; the dog clip was cut to 22 frames at 2 fps). Then `python3 -m http.server 8767 -d demo_ui` and
open `http://localhost:8767/?mode=rematch` (also `showcase`, `video`, `misses`). `demo_ui/capture_ui.mjs` films it
frame by frame with puppeteer-core, Chrome and ffmpeg.

## My results
Raspberry Pi Zero 2 W, no fan, no heatsink, cactus-compute 4.3.1, Mirage weights as pinned by that version.

| | Mirage (22 MB) | SmolVLM 256M (episode 34) |
|---|---|---|
| Glasses photo | 4.2 s warm (4.7 s first), load 1.1 s | 111.4 s |
| Peak RAM | 174 MB on that photo, 182 MB over 31 photos | 280 MB |
| My 20 desk photos (right / half / wrong) | 5 / 6 / 9 | 9 / 6 / 5 |
| Time per photo | 3.3–12 s (more objects and text = slower) | |

- It finds things well and names them badly: the outlines hug the Minion toy, the stapler and the USB hub even
  when the names are "toy soldier" and "hair dryer". Scores and notes for every photo: `results/score.md`.
- Dog clip (22 frames at 2 fps): the corgi's outline holds every frame, its label says "cow" in 5 of 22.
- Heat: 48 °C to 77 °C over 31 photos back to back (195 s), 75 °C on the dog clip. It throttles at 80 °C.
- ChipDex photos (episode 40): agreed with the cloud model's answer on 1 of 11.

## Caveats
- Cactus publishes no accuracy numbers. Right / half / wrong is my own hand scoring on my own photos, not a benchmark.
- The reasoning line can make things up, and OCR is Latin script only. Small, blurry brand text mostly came out as
  nonsense.
- All times are with boxes, scores and polygon masks requested (`fields=["bbox","score","mask"]`, `mask_format="polygons"`).

## Files
- `pi/run_mirage.py`: runs Mirage on images and logs time, peak RAM, temperature and the full JSON per image.
- `pi/overlay.py`: draws the results over the photos.
- `results/*.jsonl`: every run (`pi.jsonl` the rematch, `pi_batch.jsonl` the 20 desk + 11 ChipDex photos,
  `showcase.jsonl` the stock photos and the dog-clip frames, `mac.jsonl` a laptop check). `results/score.md`: scoring.
- `demo_ui/`: the page from the video (`index.html`, `data.js`), how the data is built and how it was filmed.
- `showcase/SOURCES.txt`: where the stock photos and the dog clip come from (Unsplash and Pexels licences).

Mirage and the cactus-compute runtime by Cactus Compute (Apache 2.0): https://huggingface.co/Cactus-Compute/mirage.
Press Start 2P font (SIL OFL) is loaded by the demo page from `demo_ui/fonts/` (not included: get it from Google Fonts).
