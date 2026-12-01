"""The exam every brain sits, on the 50 cm table (fall over or roll off = fail).

    uv run --with mujoco --with numpy --with scipy python exam.py [names...]

1. Shove: 100 ms shoves at the centre of mass, 0.10 → 0.80 N·s in 0.05 steps, toward each edge,
   3 noisy runs each. Score = the biggest shove before the first failure (both directions, all runs).
2. Lean: start tilted 0.1 → 0.8 rad, both ways. Score = the biggest lean it recovers from (pitch < 0.05
   rad for the last second, still on the table).
3. Sway: 5 s standing with sensor noise, no shoves. RMS pitch in degrees and how far it wanders.
"""

import json
import os
import sys
from multiprocessing import Pool

import numpy as np

import brains as B
import world as W

EDGE = 0.25
RES = os.path.join(os.path.dirname(__file__), "..", "results")


def make(name):
    if name == "PID":
        return B.PID(1.8, 1.0, 0.18, 0.12, 0.3)
    if name == "LQR":
        return B.LQR()
    if name == "LQR stiff":
        b = B.LQR(q=(40.0, 1.0, 40.0, 2.0)); b.name = "LQR stiff"; return b
    if name == "MPC":
        return B.MPC(edge=EDGE, plan_dt=0.02, horizon=40)
    path = name if name.endswith(".npz") else os.path.join(RES, f"{name}.npz")
    return B.Net.load(path, name=os.path.basename(name).replace(".npz", ""))


def shove_score(b):
    best = 0.0
    for imp in np.round(np.arange(0.10, 0.801, 0.05), 2):
        ok = all(not W.run(b, 3.5, pushes=[(0.5, d * imp)], seed=s, edge=EDGE)["fell"]
                 for d in (1, -1) for s in range(3))
        if not ok:
            break
        best = float(imp)
    return best


def lean_score(b):
    best = 0.0
    for a in np.round(np.arange(0.1, 0.801, 0.05), 2):
        ok = True
        for d in (1, -1):
            r = W.run(b, 4.0, start_pitch=d * a, seed=0, edge=EDGE)
            tr = np.array(r["trace"])
            ok &= (not r["fell"]) and np.abs(tr[-100:, 1]).max() < 0.05
        if not ok:
            break
        best = float(a)
    return best


def sway(b):
    tr = np.array(W.run(b, 5.0, seed=7, edge=EDGE)["trace"])
    return float(np.degrees(np.sqrt(np.mean(tr[100:, 1] ** 2)))), float(np.abs(tr[:, 3]).max() * 100)


def exam(name):
    b = make(name)
    out = dict(name=name, shove_Ns=shove_score(b), lean_rad=lean_score(b))
    out["sway_deg"], out["wander_cm"] = sway(b)
    out["params"] = getattr(b, "n_params", None)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or ["PID", "LQR", "LQR stiff", "MPC"] + [f"net_{h}" for h in (32, 16, 8, 4, 2, 1, 0)]
    with Pool(min(len(names), 10)) as p:
        res = p.map(exam, names)
    tag = os.environ.get("TAG", "exam")
    json.dump(res, open(os.path.join(RES, f"{tag}.json"), "w"), indent=1)
