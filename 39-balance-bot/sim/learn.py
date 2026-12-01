"""Teach tiny networks to copy the MPC teacher (DAgger), on the 50 cm table.

    uv run --with mujoco --with numpy --with scipy --with torch python learn.py collect   # teacher data, ~5 min
    uv run ... python learn.py ladder                                                     # train every rung

DAgger (Ross et al. 2011): round 0 the teacher drives and we record (state, teacher torque). Each later
round a student drives, the teacher only *says* what it would have done at every state the student visits,
and those labels are added. So the data covers the student's own mistakes.
"""

import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

import brains as B
import robot as R
import world as W

EDGE = 0.25
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
TEACHER = dict(edge=EDGE, plan_dt=0.02, horizon=40)
LADDER = [32, 16, 8, 4, 2, 1, 0]


class Labeler:
    """A brain wrapper: someone else drives, the teacher writes down its answer at every step."""

    def __init__(self, driver, teacher, beta):
        self.driver, self.teacher, self.beta = driver, teacher, beta
        self.S, self.U = [], []
        self.rng = np.random.default_rng()

    def reset(self):
        self.teacher.reset()
        if self.driver is not None:
            self.driver.reset()
        self.use_teacher = self.driver is None or self.rng.random() < self.beta

    def __call__(self, s):
        u = float(np.clip(self.teacher(s), -R.STALL_TORQUE, R.STALL_TORQUE))
        self.S.append(np.array(s)); self.U.append(u)
        return u if self.use_teacher else self.driver(s)


def episode_cfg(rng):
    """Random start + 1-2 random shoves toward either edge."""
    pushes = [(float(rng.uniform(0.4, 1.0)), float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.7)))]
    if rng.random() < 0.5:
        pushes.append((float(rng.uniform(1.8, 2.5)), float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.5))))
    return dict(start_pitch=float(rng.uniform(-0.5, 0.5)), pushes=pushes, seed=int(rng.integers(1e9)))


def worker(args):
    seed, n_eps, student_path, beta = args
    rng = np.random.default_rng(seed)
    teacher = B.MPC(seed=seed, **TEACHER)
    driver = B.Net.load(student_path) if student_path else None
    lab = Labeler(driver, teacher, beta)
    for _ in range(n_eps):
        cfg = episode_cfg(rng)
        W.run(lab, 3.5, edge=EDGE, **cfg)
    return np.array(lab.S), np.array(lab.U), float(np.median(teacher.ms))


def collect(round_, student_path=None, beta=0.0, n_eps=160, procs=8):
    t0 = time.time()
    jobs = [(1000 * round_ + i, n_eps // procs, student_path, beta) for i in range(procs)]
    with Pool(procs) as p:
        res = p.map(worker, jobs)
    S = np.concatenate([r[0] for r in res]); U = np.concatenate([r[1] for r in res])
    np.savez(os.path.join(OUT, f"data_r{round_}.npz"), S=S, U=U)
    print(f"round {round_}: {len(S)} labels, teacher {np.median([r[2] for r in res]):.1f} ms/decision, "
          f"{time.time() - t0:.0f} s", flush=True)


def load_data():
    files = sorted(f for f in os.listdir(OUT) if f.startswith("data_r"))
    S = np.concatenate([np.load(os.path.join(OUT, f))["S"] for f in files])
    U = np.concatenate([np.load(os.path.join(OUT, f))["U"] for f in files])
    return S, U


def train(hidden, S, U, steps=6000, seed=0):
    """One hidden layer of `hidden` tanh neurons (0 = linear). Adam on mean squared error."""
    import torch
    torch.manual_seed(seed)
    X = torch.tensor(S * B.Net.IN_SCALE, dtype=torch.float32)
    Y = torch.tensor(U / B.Net.OUT_SCALE, dtype=torch.float32)[:, None]
    if hidden:
        net = torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
    else:
        net = torch.nn.Sequential(torch.nn.Linear(4, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        idx = torch.randint(0, len(X), (2048,))
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        full = ((net(X) - Y) ** 2).mean().item()
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    layers = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in lin]
    return B.Net(layers, name=f"{hidden} neurons"), full


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "collect":
        collect(0)
        for r in (1, 2, 3):
            S, U = load_data()
            net, mse = train(16, S, U, steps=3000)
            path = os.path.join(OUT, f"dagger_student_r{r}.npz"); net.save(path)
            print(f"  student 16 after round {r - 1}: mse {mse:.4f}", flush=True)
            collect(r, path, beta=0.3)
    elif cmd == "ladder":
        S, U = load_data()
        print(len(S), "labels")
        log = {}
        for h in LADDER:
            net, mse = train(h, S, U)
            net.save(os.path.join(OUT, f"net_{h}.npz"))
            log[h] = dict(mse=mse, params=net.n_params)
            print(h, "neurons", net.n_params, "numbers, mse", round(mse, 5), flush=True)
        json.dump(log, open(os.path.join(OUT, "ladder_train.json"), "w"), indent=1)
