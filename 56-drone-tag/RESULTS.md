# Drone tag: small training test, 27 Dec 2026

Everything here was measured by us, in simulation, on the Mac (Apple M5, CPU only). No A100 was free on Colab, so no compute units were used.
The tables for `fair` below are run 1. Percentages move a lot between runs, so quote the run we show.

**The game** (`sim/tag_env.py`): episode 27's drone model (44.5 g, 50 ms motor lag), two per game. A tag is centres within 20 cm. Hitting a wall, the
floor or the ceiling loses. A round is 10 s. Each brain: 34 inputs, 64, 64, 4 motor powers = 6,660 numbers, 100 times a second.
**Training** (`colab/train_tag.py`): both learn at once with PPO, 4,096 games in parallel. Half the games are newest against newest, half are against older versions.
Physics check: episode 27's brain, unchanged, flies cleanly here and catches a wandering target in 99 to 100% of 512 games.

| Run | Setup | Result |
|---|---|---|
| `open` | 4 x 4 x 2.2 m, equal drones, stopped at 45M steps | Chaser wins too fast: about 1.5 s a round from 25M on. Not watchable |
| `fair` | 6 x 6 x 3 m, chaser limited to 85% motor power, 100M steps, 18 min | **Works.** The lead changes hands, rounds of 3 to 9 s |
| `pillars` | `fair` plus five pillars, 39M more steps | **Doesn't work yet.** Mostly crashes, 2.5 s rounds. A first try with little exploration was worse |

## The arms race (`fair`, 512 games a stage, each stage against its own rival; `tools/habits.py`)
| Steps | What the runner does | Survives | Tagged |
|---|---|---|---|
| 10M | Can barely fly, crashes in 71% | 0% | 3% |
| 20M | Goes to the ceiling: in the top 50 cm 97% of the time | 69% | 20% |
| 30M | Still at the ceiling, but the chaser has worked it out | 0% | 90% |
| 45M | Still high, now circling | 57% | 35% |
| 65M | Faster, starting to come down | 0% | 47% |
| 100M | Uses the whole room (top 50 cm only 27% of the time), up to 5.5 m/s | 37% | 29% |

At 20M the chaser follows the runner up but stays about 1.1 m away (median), and crashes in only 1% of rounds. At 30M it gets level (0.1 m below) and
comes in flat, reaching 2.3 m/s (`tools/chase.py`). So don't say it hits the ceiling trying, or that it slows down for the tag.
Late on, 95% of the chaser's crashes are into walls. We haven't shown that the runner causes them on purpose.
Every stage against every stage: `results/runs/fair/table.json`. From 15M on, the 100M runner beats every chaser at least 59% of the time.
It isn't a clean ladder: the 65M chaser beats the 65M runner 89% of the time but the older 35M runner only 61%.

## The stranger (`tools/stranger.py`, 512 games each)
Episode 27's brain only knows how to fly to a point. Told to fly at the runner, with the same 85% power limit:

| Runner | Lives against its own rival | Lives against the stranger | Crashes against the stranger |
|---|---|---|---|
| 20M | 69% | 7% | 4% (tagged 89%) |
| 35M | 36% | **59%** | 19% |
| 45M | 68% | 17% | 21% |
| 65M | 12% | 4% | 77% |
| 85M | 34% | 4% | 73% |
| 100M | 62% | **2%** | 80% |

"Lives" counts the chaser crashing too. In the 100M crashes the stranger is typically 2.5 m away, and 88% are into a wall.

**This is not general.** Three runs from different random starts, plus two whose runner also practised against versions of ep 27's drone
(`mixed`). Runner lives, % of 512 games (`tools/cross.py`, `results/cross.txt`):

| Runner | Its own rival | Chasers from the other four runs | Ep 27's drone |
|---|---|---|---|
| run 1 | 60 | 62 to 81 | **3** |
| run 2 (a poor flier, crashes in most games) | 15 | 16 to 34 | 4 |
| run 3 | 43 | 73 to 92 | **89** |
| mixed 1 | 46 | 36 to 65 | 28 |
| mixed 2 | 44 | 71 to 95 | 32 |

Runners cope with chasers they never met, and run 3's handles ep 27's drone easily. Don't say "it learned its opponent, not the game".
Whether practising with strangers helps is unclear: 28 and 32 against 3, 4 and 89 without it.

## Left alone, they crash (`tools/alone.py`, 1,024 games each, `results/alone.json`)
The chaser only hovers near its start and never chases. **All five runners crash more than when they are hunted.** Rounds last longer with no
chaser to end them, so the last columns count crashes per 10 seconds of flying.

| Runner | Crashes when chased | Crashes when left alone | Per 10 s, chased | Per 10 s, alone |
|---|---|---|---|---|
| run 1 | 9% | **43%** | 0.16 | 0.63 |
| run 2 | 65% | 97% | 3.10 | 4.35 |
| run 3 | 12% | 34% | 0.30 | 0.44 |
| mixed 1 | 22% | 79% | 0.43 | 1.84 |
| mixed 2 | 15% | 44% | 0.39 | 0.56 |

79 to 99% of the crashes when left alone are into a wall, with the hovering drone typically 3 to 5 m away. Likely reason (not proven): a chaser that doesn't
chase never came up in practice, so the brain is guessing.

## The fix: a lazy chaser in one practice game in eight (`--idle`, 100M steps from scratch, `results/alone_idle.json`)
| Start | Crashes when left alone, before | After | Crashes when hunted by its own rival, before | After |
|---|---|---|---|---|
| same as run 1 (`idle_s1`) | 43% | **7%** | 9% | 24% |
| same as run 3 (`idle_s3`) | 34% | **17%** | 12% | 19% |

Two of two improved. The rivals are new too, so the "hunted" columns aren't like for like. Alone, the fixed runner drifts at 0.4 m/s (median) near the ceiling.

## The final (`idle_s1`, on the board, `tools/final.py`)
The rule was set before playing: first rounds in order, nothing skipped. Red wins 3-1: blue crashes 4.05 s, tag 2.15 s, red crashes 5.53 s, tag 2.09 s.
Over 512 games red wins 64% (41% tags, 23% blue crashes). Ten of ten matches on the board end exactly as on the Mac.
`results/preview_final.mp4` is the four rounds at half speed.

## The ceiling trick, in the first five runs
The runner spent at least 85% of its time in the top 50 cm at some stage in four of five runs (97 to 99% in three of them; run 3 peaked at 62%).
In all five the chaser then caught up: the runner survived 1% or less of rounds at some stage between 20M and 45M steps.

## Both brains on the chip (27 Dec, ESP32-S3 N16R8 at 240 MHz; `tools/chip_match.py`, `results/chip_match.json`)
- 13,320 numbers in both brains, 52 KiB, float32 in internal RAM. The whole program is 359 KB, 11% of its flash partition. 291 KB of internal RAM stays free.
- **0.28 ms per brain, 0.56 ms for both: 5.6% of each 10 ms step.**
- Largest difference from the Mac in any motor command, over 200 real positions: 0.0000004.
- Ten matches (the 100M brains, seeds 0 to 9): all ten end the same way at the same time as on the Mac. 2 tags, 4 chaser crashes, 2 runner crashes, 2 survivals.
- The Mac runs the physics and waits for the chip, so the USB trip adds no delay in the game.

## Clip
`results/preview_games.mp4`: four real games at half speed (5M, 20M, 35M, 90M steps). The 35M one is a tag at 9.99 s of a 10 s round.
I picked the longest tag out of 64 games for each, so they aren't typical.

## Run it
`PYTHONPATH=sim TAG_HALF=3 TAG_ZHI=3 CHASER_MAX=0.85 python colab/train_tag.py --name fair --iters 760 --snaps 20 --out results/runs` (needs `jax`, `numpy`; `mujoco` for clips)

## Not done
A cross-check of tag games in MuJoCo physics.
