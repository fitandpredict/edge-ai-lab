# 53 · This $5 Chip Plays Chess. It Never Thinks Ahead.

[TinyPawn](https://github.com/Xtardy/tinypawn) by Xavier Tardy is a chess transformer that picks a move in one look,
with no search. The video plays it on a real ESP32-S3, then puts it against a rival that does look ahead. This folder is
the rival, the match script and the results. TinyPawn itself lives in its own repo.

## Run it

You need the TinyPawn repo and its `goliath.bin` weights, a C compiler, and Python with `chess` (`pip install chess`).

```bash
# 1. build TinyPawn's PC engine as its README says, and note where the program and goliath.bin are
# 2. build the rival (chess_pos.c and chess_pos.h come from the TinyPawn repo)
cc -O2 -I . -I path/to/chess_pos -o search search.c rival.c path/to/chess_pos/chess_pos.c
# 3. play for about 45 seconds: seed, positions per move, engine, weights
python duel.py 0 34000 path/to/goliath path/to/goliath.bin
```

On the chip: put `rival.c` and `rival.h` next to TinyPawn's engine sources and use this `tinypawn_usb.ino`. It adds one
serial command, `rival <ms> <fen>`, which runs the look-ahead engine on the board for that long.

## My results

- ESP32-S3 N16R8: TinyPawn takes 3.69 s a move. In that time the rival gets through about 34,000 positions, about 4 plies
  deep (27,600 in 3.0 s, averaged over 7 positions, then scaled).
- 156 games on a Mac: TinyPawn won 124, drew 27, lost 5 (`results/duel_runs.txt`).
- The filmed game, Claude playing like a beginner against the chip: 0-1 in 33 moves (`results/claude_vs_chip.pgn`).
  19 of the chip's 33 moves were Stockfish 19's first choice at depth 16 (`results/review.txt`).

## Caveats

- The rival is simple: alpha-beta, piece values and a small bonus for good squares, written in an evening. A tuned classic
  engine could be stronger on this chip, and TinyPawn's maker says so too.
- The match ran on a Mac with the rival capped at 34,000 positions a move. TinyPawn's PC engine gave the same move as the
  chip in all 8 positions I compared.
- Each run plays for a fixed 45 s, so a faster or slower computer plays a different number of games.
- White was already losing for most of the filmed game, which makes good moves easier to find.

## Files

- `rival.c`, `rival.h`: the look-ahead engine.
- `search.c`: the rival as a PC program (reads FENs, prints move, depth, positions).
- `duel.py`: TinyPawn against the rival.
- `tinypawn_usb.ino`: TinyPawn's USB firmware with the `rival` command added.
- `results/`: the match runs, the filmed game and its Stockfish check.

`tinypawn_usb.ino` is from TinyPawn, MIT licence (`LICENSE-tinypawn`), with the `rival` command added.
