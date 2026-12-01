# 39 · How Few Neurons Does It Take to Balance a Robot?

A two-wheeled balancing robot in MuJoCo, a planner that imagines 1,024 futures before every move (the teacher), and
tiny neural networks taught to copy it (DAgger). Then the networks get cut down, neuron by neuron and bit by bit, and
every brain sits the same exam on a 50 cm table. Simulation only: no hardware was used, and the microcontroller
times are estimates. Full numbers: [RESULTS.md](RESULTS.md).

| Brain | Numbers | Biggest shove survived | Lean it recovers from |
|---|---|---|---|
| Teacher (MPPI, 1,024 futures) | – | 0.55 N·s | 0.60 rad |
| 32 / 16 / 8 neurons | 193 / 97 / 49 | 0.55 | 0.60 |
| 2 neurons | 13 | 0.45–0.50, shakes at 2.75 Hz | fails |
| 0 neurons (a straight line) | 5 | 0.50 | 0.60 |
| 12-bit brain (linear, 3-bit weights `[2, 1, 1, 3]` × scale) | 4 | 0.50 | 0.30 |
| LQR, hand-tuned | 4 | 0.35 | 0.50 |
| LQR, retuned (position weight ×10) | 4 | 0.50 | 0.60 |

## Run it

Everything runs with [uv](https://docs.astral.sh/uv/) from `sim/`:

```bash
cd sim
uv run --with mujoco --with numpy --with scipy --with torch python learn.py collect   # teacher data, ~5 min on 8 cores
uv run --with mujoco --with numpy --with scipy --with torch python learn.py ladder    # train 32 → 0 neurons
uv run --with mujoco --with numpy --with scipy --with torch python seeds.py           # small rungs, 3 seeds each
uv run --with mujoco --with numpy --with scipy python quant.py                        # 8 → 2-bit weights
uv run --with mujoco --with numpy --with scipy python exam.py                         # the exam (or: exam.py net_8 LQR)
```

## What's here

- `sim/robot.py`: the robot's constants, the MuJoCo model (the "real world") and the textbook planar model the
  controllers think it is.
- `sim/world.py`: runs a brain at 100 Hz on noisy sensor readings, with shoves and the table edge.
- `sim/brains.py`: PID, LQR, the MPPI teacher wrapped around LQR's feedback, and the tiny numpy network.
- `sim/learn.py`, `seeds.py`: DAgger (4 rounds, 178,003 labelled states) and the ladder of students.
- `sim/quant.py`: symmetric per-layer weight quantization.
- `sim/exam.py`: shove, lean and sway tests. `curve.py`, `edge_test.py`, `lean_test.py`, `mpc_tune.py` are the
  experiments from building it.
- `results/`: every exam as JSON and every trained network (`net_<neurons>[_s<seed>][_q<bits>].npz`). The teacher's
  training data isn't included (`learn.py collect` makes it again).

DAgger: Ross, Gordon & Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online
Learning", AISTATS 2011. MuJoCo is Apache-2.0.
