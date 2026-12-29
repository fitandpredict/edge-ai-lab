# 59 · I Put a Worm and a Fly in Doom

Doom runs on an ESP32-S3 with a 1.3" OLED, and five players on the same chip take turns playing it: Dice (random buttons), the worm (the
wiring map from [episode 55](../55-worm-brain)), the fly (the eye and escape cells from [episode 28](../28-fly-brain)), the Insider (a small
net that reads the game's memory) and Eyes (a small vision net that gets only the OLED's 128x64 dots). The worm and the fly were never
trained.

## Get the parts that aren't here

```bash
./setup.sh
```

This fetches the Doom engine and ESP-NN from their own repositories, at the versions I used, and applies a nine-line patch.

You also need two game files in `wad/`. They aren't in this repo:

| File | Where from | MD5 |
|---|---|---|
| `doom1.wad` (shareware 1.9) | Debian package [doom-wad-shareware](https://packages.debian.org/bookworm/doom-wad-shareware) | `f0cefca49926d00903cf57551d901abe` |
| `prboom-plus.wad` | Debian package [prboom-plus](https://packages.debian.org/bookworm/prboom-plus) | `f6a39234bf0de0305890e5152e9795e6` |

A `.deb` is an archive: `ar x file.deb`, then `tar xf data.tar.xz`. The files are in `usr/share/games/doom/`.

## Run it on the board

You need an ESP32-S3 N16R8 (16 MB flash, 8 MB PSRAM), a 1.3" SH1106 I2C OLED and ESP-IDF 5.4. The four wires are all on one side of the board:

| OLED | ESP32-S3 |
|---|---|
| VCC | 3V3 |
| GND | G |
| SDA | 8 |
| SCL | 9 |

GPIO 2 carries a buzzer signal. Leave it free, or put a passive buzzer there through 100 ohm.

```bash
cd firmware/doom
idf.py build
idf.py -p PORT flash
esptool.py --chip esp32s3 -p PORT -b 921600 write_flash 0x200000 ../../wad/doom1.wad 0x640000 ../../wad/prboom-plus.wad
```

After six seconds of title screen the players take over, round after round. To see one round of your choice:

```bash
python tools/pick_round.py PORT worm 78
```

## Run it on a Mac, without a board

The same engine, rules, brains and picture code build for the Mac (it needs Apple's compiler: `xcode-select --install`).

```bash
pip install -r requirements.txt
mac/build.sh
python mac/rounds.py 1 100 dice worm fly insider eyes
python mac/render_round.py worm 78 worm78      # draws the round as video, needs ffmpeg
```

`-v` prints each round the way the board does. The `trace` at the end of a line is a fingerprint of every position and health value in the
round, so equal traces mean the board and the Mac played the same round. `worm-numb` and `fly-numb` play with their senses switched off.

## My results

Average seconds alive over the same 100 rounds (two minutes at most), run on the Mac with the board's timing:

| Player | Seconds | Kills a round |
|---|---|---|
| Dice | 19.3 | 0.09 |
| Worm | 23.2 | 0.27 |
| Fly | 25.0 | 0 |
| Insider | 55.1 | 2.77 |
| Eyes | 67.6 | 4.17 |

Changing the room (`room=1` lights out, `room=2` new wallpaper) makes no difference to the players that don't look:

| Player | Normal | New wallpaper | Lights out |
|---|---|---|---|
| Insider | 55.1 | 55.1 | 55.1 |
| Eyes | 67.6 | 56.6 | 39.5 |

On the board the game keeps its 35 steps a second, with about 33 pictures a second on the OLED. One decision by Eyes takes about 42 ms on the
second core. The raw output is in `results/`.

## Train your own

```bash
python mac/train_insider.py 6 insider.npz
python mac/export_insider.py insider.npz

python mac/train_eyes.py copy copy.pt 7
ARENA_ROOM=4 python mac/train_eyes.py practise eyes.pt 15 --start copy.pt --games 256 --lr 2e-4 --ent 0.003 --gamma .995 --kill .5 --hit .05
python mac/export_eyes.py eyes.pt
```

The numbers are minutes. `copy` learns to press what the Insider would press. `practise` has no teacher, only the score, and `ARENA_ROOM=4`
changes the light, and often the walls, in most practice rounds. My Eyes had about an hour in several goes, so one run won't match it. The exports overwrite the
nets in the firmware: rebuild afterwards.

## Caveats

- One room (the last one of Doom's first level, doors off), one kind of enemy, and the first one always comes from the left.
- The worm and the fly are wiring maps with the game plugged into them. What counts as a touch, and what "back up" or "jump" does in Doom, are
  my rules. So is the guess about which worm links mean "stop".
- The worm and the fly are level: on 500 other rounds you can't tell them apart.
- The Insider knows where everything is, even behind it. Eyes learned from it first.
- The Mac version runs on macOS only. Training Eyes uses the Apple GPU.

## Files

- `firmware/doom/components/arena/`: the room, the rules and the five players
- `firmware/doom/components/prboom-esp32-compat/`: screen, buzzer and system code
- `firmware/doom/components/standin/`, `tools/risk_check.py`: the speed test with stand-in nets (`idf.py build -DRISK_CHECK=1`)
- `firmware/doom/main/app_main.c`: whose turn it is; game on one core, brains on the other
- `mac/`: the Mac version, training, and `can_it_see.py`, the test of whether a small net can find an imp in the dots at all
- `tools/record.py`: saves the exact dots the board sends to the OLED
- `patches/prboom.patch`: our nine lines in the engine

## Licence and credits

**This folder is GPL-2.0-or-later** (see `LICENSE`), not MIT like the rest of the repo, because it is built on PrBoom.

- Engine: PrBoom, through [arkadijs/esp32-doom](https://github.com/arkadijs/esp32-doom) and [Viteckpl/Doomek](https://github.com/Viteckpl/Doomek).
  The files in `prboom-esp32-compat/`, `mac/platform.c` and parts of `mac/shim/` and `tools/record.py` come from Doomek. Changed on 28 and 29 December 2026: an I2C
  screen driver in place of SPI, the picture code moved to its own file, USB in place of the serial port, a new flash map, ESP-IDF 5.4, and
  their bot left out.
- [ESP-NN](https://github.com/espressif/esp-nn), Espressif, Apache-2.0 (downloaded, not included)
- Worm wiring: Cook et al. 2019 through [OpenWorm c302](https://github.com/openworm/c302) (MIT, licence next to the file). Go and stop signs:
  Fenyves et al. 2020 (CC BY 4.0), plus my own guess on the touch links
- Fly wiring: MaleCNS v1.0, Janelia (CC BY 4.0), through [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) (MIT), cut down to 319 cells
- Doom is id Software's. Its game file is not covered by this licence.
