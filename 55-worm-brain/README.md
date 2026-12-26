# 55 · I Put a Worm's Brain on a $5 Chip. It Ran the Wrong Way.

The wiring map of the worm C. elegans (448 cells with the muscles, about 6,500 links) running on an ESP32-S3. Poke it at the
front and a real worm backs up. This one runs forward, until you decide what a few of its wires mean.

## Run it without a board

```bash
python3 web/server.py none
```

Then open `http://127.0.0.1:8779/?replay=map_vs_published` to replay what the chip sent. The other recordings are `guess_vs_scrambled` and
`guess_vs_kept14`.

## Run it on the chip

You need an ESP32-S3 N16R8 (16 MB flash, 8 MB PSRAM), `arduino-cli` with the esp32 boards installed, and `pip install pyserial`.

```bash
./build.sh
./flash.sh /dev/cu.usbmodemXXXX              # overwrites the program on the board (macOS, zsh)
python3 tools/check_chip.py /dev/cu.usbmodemXXXX   # does the chip match a computer? expects PASS, 16 tests
python3 web/server.py /dev/cu.usbmodemXXXX   # click a worm to poke it
```

The chip runs the brain. The page only draws the body, and the wriggle is an animation.

## Test it on a computer

```bash
python3 tools/make_maps.py maps
clang -O2 -DRECT=1 tools/graded.c -o graded -lm
./graded maps/plain.txt 0 0.9 1 0        # the map alone: front and tail both go forward (minus)
./graded maps/signed.txt 2 0.9 1 500     # my "stop" guess, 500 shuffles with 14 links kept
```

For the published signs, download S1 Data from [Fenyves et al. 2020](https://doi.org/10.1371/journal.pcbi.1007974), `pip install openpyxl`, and run
`python3 tools/make_maps.py maps S1_Data.xlsx`. `tools/make_brain.py maps/plain.txt maps/plus.txt maps/signed.txt maps/cells.txt` then rebuilds
`brain.h`.

## Results

| Brain | Result |
|---|---|
| Map alone | tail right, front wrong at all four strengths |
| Published signs | front still wrong, and leaning further forward |
| Touch-to-command links set to "stop" (my guess) | both right at strengths 0.5 and 0.9, not at 1.5 or 3 |
| All links shuffled, on the chip | 100 of 500 pass |
| All but 14 links shuffled, on the chip | 486 of 500 pass |

The raw output is in `results/`. A computer run draws different shuffles, so it gives 96 and 483 at the same strength.

## Caveats

- I picked the "stop" guess when I already knew the right answer, and it sits on the same 14 links the last test keeps.
- It's a very simple worm: no hormones and no body pushing back. The answer is read at the command cells, because the motor cells never got both right.
- My first planned test used spiking cells, and the real map failed it in all 12 runs (`results/spiking.txt`, code not included).

## Credits

- Wiring: Cook et al. 2019, `data/herm.csv` from [OpenWorm c302](https://github.com/openworm/c302) (MIT, `data/LICENSE-openworm-c302`)
- Go and stop predictions inside `brain.h`: Fenyves et al. 2020, PLOS Computational Biology (CC BY 4.0), with unknown signs set to "go"
- The "stop" idea: Schafer 2015, Pflugers Archiv, which marks a few of these links as inferred to be inhibitory. I extended it to all of them.
