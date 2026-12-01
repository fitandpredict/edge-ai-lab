# Episode 39 build log and measured numbers

Everything here was measured by us in simulation on 1 Dec 2026 (Mac, MuJoCo 3, CPU), unless marked *estimate*.
No ESP32 was used.

## Setup

- **Robot** (`sim/robot.py`): two-wheeled balancer, 0.6 kg body (COM 9 cm above the axle), 34 mm wheels,
  motors with a torque-speed line (0.36 N·m stall, 45 rad/s no-load → ~1.5 m/s top speed), gearbox drag.
  MuJoCo 1 ms physics with floor contact; brains run at 100 Hz on noisy IMU + encoder readings.
- **Two physics models:** brains are designed / plan with a textbook planar model; they are tested in MuJoCo.
- **The exam** (`sim/exam.py`) on a 50 cm table (roll off or fall over = fail):
  - *Shove:* 100 ms push at the centre of mass, 0.10 → 0.80 N·s in 0.05 steps, both directions, 3 noisy runs each; score = biggest before the first failure.
  - *Lean:* start tilted 0.1 → 0.8 rad both ways; score = biggest it settles from.
  - *Sway:* 5 s standing, RMS pitch.

## The teacher (`sim/brains.py: MPC`)

MPPI wrapped around LQR's feedback: 1,024 imagined futures, 0.8 s ahead (40 × 20 ms), knows where the table edge is.
**5.0 ms per decision on the Mac** (single process, p95 5.1 ms), **163,840 model steps per decision**.
Plain MPPI (no LQR inside) chattered at ±3.6 rad/s before any shove and dropped small shoves: wrapping it around LQR fixed that.

*Estimate, Chip:* episode 27 measured ~22 M multiply-adds/s for float nets on the ESP32-S3 (6,212-weight net in
284 µs with SIMD). The teacher is ~7–10 M floating-point ops per decision → **~150–250 ms on Chip vs a 10 ms budget**.

## Teaching (`sim/learn.py`)

DAgger, 4 rounds × 160 episodes (random start lean ±0.5 rad, 1–2 random shoves up to 0.7 N·s):
**178,003 labelled states**, ~5 min on 8 processes. Students: one hidden tanh layer, Adam, 6,000 steps, ~10 s each.

## The ladder (`results/exam.json`, `exam_seeds.json`)

| Brain | Numbers | Imitation error (MSE) | Biggest shove | Lean | Sway |
|---|---|---|---|---|---|
| MPC teacher | (1,024 futures) | — | **0.55 N·s** | 0.60 rad | 0.11° |
| 32 neurons | 193 | 0.0038 | 0.55 | 0.60 | 0.10° |
| 16 neurons | 97 | 0.0041 | 0.55 | 0.60 | 0.09° |
| 8 neurons | 49 | 0.0040 | 0.55 (3/3 seeds) | 0.60 | 0.09° |
| 4 neurons | 25 | 0.0041–0.011 | 0.55 (2/3 seeds) | 0.60 | 0.10° (1 seed shakes 3.9°) |
| 3 neurons | 19 | 0.0045–0.011 | 0.55 (2/3 seeds) | 0.60 | 0.10° (1 seed shakes 4.6°) |
| **2 neurons** | 13 | 0.0114 | 0.45–0.50 | **fails** | **4.4–5.1° (all 3 seeds shake, 2.75 Hz)** |
| 1 neuron | 7 | 0.0120 | 0.50 | 0.60 | 0.24° |
| 0 neurons (linear) | 5 | 0.0119 | 0.50 | 0.60 | 0.24° |
| LQR (hand-tuned) | 4 | — | 0.35 | 0.50 | 0.11° |
| LQR stiff (position weight ×10) | 4 | — | 0.50 | 0.60 | 0.14° |
| PID (grid-searched) | 5 gains | — | 0.35 | 0.55 | 0.11° |

**Why neurons help:** the 8-neuron net is steep near upright (pitch gain 1.16 N·m/rad) and flattens out at the motor
limit. A straight line can't do both, so the linear student comes out at half LQR's steepness (0.43) and sways 2.4× more.

**Why 2 neurons shake:** every shaky student (all 2-neuron seeds and the bad 3/4-neuron seeds) pushes harder than the
linear one but brakes less: lean gain 0.56–0.59 with falling-speed (pitch-rate) gain 0.009–0.020, vs the linear student's
0.42 / 0.028 and LQR's 0.87 / 0.107. Lots of push, no brakes: an underdamped 2.75 Hz wobble. Their imitation error is the same as the linear student's, so the
training score can't tell a calm brain from a shaky one; only the exam can.

## Squeezing the numbers (`sim/quant.py`, `results/exam_quant.json`)

Per-layer symmetric weight quantization, float activations, 32-bit biases.

| Bits | 32 neurons | 8 neurons | 4 neurons | 0 neurons (linear) |
|---|---|---|---|---|
| 8 | 0.55 ✓ | 0.55 ✓ | 0.55 ✓ | 0.50 ✓ |
| 6 | 0.55 ✓ | 0.55 ✓ | 0.55 ✓ | 0.50 ✓ |
| 4 | 0.50 ✓ | **rolls off the table** | 0.50 ✓ | 0.50 ✓ |
| 3 | falls | 0.50 ✓ | falls | 0.50 ✓ (lean 0.30) |
| 2 | falls | falls | falls | falls |

- 8-neuron at 4 bits: rounding flipped its position gain (+0.155 → −0.06), so it steers *away* from home: 19 cm drift, off the table.
- Linear at 2 bits: the pitch-rate and position gains round to zero, no damping, falls.
- **The smallest brain that passed:** linear, 3-bit, bias removed: weights `[2, 1, 1, 3]` × one scale.
  **12 bits.** Survives a 0.5 N·s shove (same as full precision), settles from 0.30 rad (17°), sways 0.32°.

## Chip without a Chip (*estimates* from episode 27's measured throughput)

| Brain | Work per decision | Chip time (est.) | Share of the 10 ms step |
|---|---|---|---|
| MPC teacher | ~7–10 M flops | ~150–250 ms | 15–25× too slow |
| 8 neurons | 40 multiply-adds + 8 tanh | ~5–10 µs | ~0.1% |
| 12-bit linear | 4 multiply-adds | < 1 µs | ~0% |

Mac numpy: 8-neuron net 2.0 µs per decision (Python overhead dominated).

## What this sim doesn't show

Real motors have deadband and backlash, IMUs drift, wheels slip on real floors, and the robot here is planar-symmetric
(no steering). The Chip times are estimates, not measurements.
