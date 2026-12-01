"""Every brain the robot gets. Each one maps the 4-number state to a wheel torque.

    PID       pitch PID + a weak position/velocity loop (the hobby classic)
    LQR       4 numbers, u = -K s, designed on the planar model
    MPC       MPPI: imagines 1,024 futures 0.6 s ahead with the planar model before every decision
    Net       a tiny MLP (numpy), trained to copy MPC
"""

import time

import numpy as np
from scipy.linalg import solve_discrete_are

import robot as R


class PID:
    name = "PID"

    def __init__(self, kp=1.2, ki=2.0, kd=0.12, kx=0.12, kv=0.25):
        self.k = (kp, ki, kd, kx, kv)
        self.reset()

    def reset(self):
        self.i = 0.0

    def __call__(self, s):
        kp, ki, kd, kx, kv = self.k
        # Outer loop: lean a little toward home. Inner loop: PID on pitch around that target.
        target = -np.clip(kx * s[2] + kv * s[3], -0.15, 0.15)
        e = s[0] - target
        self.i = np.clip(self.i + e * R.DT, -0.05, 0.05)
        return kp * e + ki * self.i + kd * s[1]


def lqr_gain(q=(40.0, 1.0, 4.0, 2.0), r=40.0):
    A, B = R.linearize()
    # Exact zero-order-hold discretisation via the matrix exponential.
    from scipy.linalg import expm
    n = 4
    Mx = np.zeros((n + 1, n + 1)); Mx[:n, :n] = A; Mx[:n, n:] = B
    E = expm(Mx * R.DT)
    Ad, Bd = E[:n, :n], E[:n, n:]
    Q, Rm = np.diag(q), np.array([[r]])
    P = solve_discrete_are(Ad, Bd, Q, Rm)
    K = np.linalg.solve(Rm + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
    return K.ravel()


class LQR:
    name = "LQR"

    def __init__(self, **kw):
        self.K = lqr_gain(**kw)

    def reset(self):
        pass

    def __call__(self, s):
        return -float(self.K @ s)


class MPC:
    """MPPI (Williams et al. 2017) wrapped around LQR: every imagined future runs LQR's feedback plus a
    sampled torque *correction* plan; the corrections are averaged, weighted by exp(-cost / lambda).
    Near upright the best correction is ~0, so it behaves like LQR; when the motors saturate the
    planner finds what LQR can't (e.g. braking early, using the lean)."""
    name = "MPC"

    def __init__(self, samples=1024, horizon=50, plan_dt=0.01, sigma=0.15, lam=0.1, iters=1, seed=0,
                 w=(30.0, 0.3, 3.0, 1.0, 0.002), feedback=True, edge=None):
        self.edge = edge
        self.n, self.h, self.pdt, self.sigma, self.lam, self.iters = samples, horizon, plan_dt, sigma, lam, iters
        self.w = w
        self.K = lqr_gain() if feedback else np.zeros(4)
        self.rng = np.random.default_rng(seed)
        self.reset()
        self.ms = []

    def reset(self):
        self.plan = np.zeros(self.h)

    def cost(self, S, U):
        wth, wthd, wx, wxd, wu = self.w
        th, thd, x, xd = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
        c = wth * th**2 + wthd * thd**2 + wx * np.clip(x, -2, 2)**2 + wxd * xd**2 + wu * U**2
        if self.edge is not None:  # a wall of cost at the table edge, with a soft margin before it
            over = np.maximum(np.abs(x) - (self.edge - 0.08), 0)
            c = c + 2000.0 * over**2 + 1000.0 * (np.abs(x) > self.edge)
        return c

    def __call__(self, s):
        t0 = time.perf_counter()
        for _ in range(self.iters):
            noise = self.rng.normal(0, self.sigma, (self.n, self.h))
            noise[0] = 0.0          # keep the current plan as a candidate
            noise[1] = -self.plan   # and plain LQR
            V = self.plan[None] + noise
            S = np.repeat(s[None], self.n, 0)
            total = np.zeros(self.n)
            dead = np.zeros(self.n, bool)
            keep = getattr(self, "ghosts", None) is not None
            if keep:
                gi = np.concatenate([[0], self.rng.choice(np.arange(2, self.n), 31, replace=False)])
                path = [S[gi][:, [0, 2]].copy()]
            for k in range(self.h):
                U = -(S @ self.K) + V[:, k]
                S = R.step(S, U, self.pdt, sub=2)
                dead |= np.abs(S[:, 0]) > 1.45
                total += self.cost(S, U) + 1000.0 * dead
                if keep:
                    path.append(S[gi][:, [0, 2]].copy())
            total += 5 * self.cost(S, np.zeros(self.n))  # terminal
            if keep:  # (32, h+1, 2) pitch + position per imagined future, its cost rank, and whether it fell
                rank = np.argsort(np.argsort(total))[gi] / self.n
                self.ghosts.append(dict(path=np.stack(path, 1), rank=rank, dead=dead[gi]))
            wts = np.exp(-(total - total.min()) / self.lam)
            wts /= wts.sum()
            self.plan = wts @ V
        u = -float(self.K @ s) + float(self.plan[0])
        shift = R.DT / self.pdt
        self.plan = np.interp(np.arange(self.h) + shift, np.arange(self.h), self.plan)
        self.ms.append((time.perf_counter() - t0) * 1e3)
        return u


class Net:
    """A plain MLP: tanh hidden layers, linear output, inputs scaled by fixed constants."""
    IN_SCALE = np.array([1 / 0.3, 1 / 3.0, 1 / 1.0, 1 / 1.0])
    OUT_SCALE = R.STALL_TORQUE

    def __init__(self, layers, name=None):
        self.layers = layers  # list of (W, b) numpy arrays
        hidden = [W.shape[1] for W, _ in layers[:-1]]
        self.name = name or ("Net " + "x".join(map(str, hidden)) if hidden else "Net linear")

    @property
    def n_params(self):
        return sum(W.size + b.size for W, b in self.layers)

    @property
    def n_neurons(self):
        return sum(W.shape[1] for W, _ in self.layers[:-1])

    def reset(self):
        pass

    def __call__(self, s):
        h = np.asarray(s) * self.IN_SCALE
        for W, b in self.layers[:-1]:
            h = np.tanh(h @ W + b)
        W, b = self.layers[-1]
        return float((h @ W + b)[0]) * self.OUT_SCALE

    @staticmethod
    def load(path, name=None):
        z = np.load(path)
        n = len([k for k in z.files if k.startswith("W")])
        return Net([(z[f"W{i}"], z[f"b{i}"]) for i in range(n)], name)

    def save(self, path):
        np.savez(path, **{f"W{i}": W for i, (W, _) in enumerate(self.layers)},
                 **{f"b{i}": b for i, (_, b) in enumerate(self.layers)})
