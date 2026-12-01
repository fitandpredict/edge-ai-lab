"""Survival curve: fraction of 3 noisy runs still standing 3 s after a shove of each size."""
import sys, json, numpy as np, brains as B, world as W

def curve(b, imps, seeds=3, direction=1, **kw):
    return [float(np.mean([not W.run(b, 3.0, pushes=[(0.5, direction * i)], seed=s, **kw)["fell"] for s in range(seeds)])) for i in imps]

if __name__ == "__main__":
    imps = np.round(np.arange(0.4, 1.31, 0.05), 2)
    out = {"imps": imps.tolist()}
    for b in [B.PID(1.8, 1.0, 0.18, 0.12, 0.3), B.LQR(), B.MPC()]:
        out[b.name] = curve(b, imps); print(b.name, out[b.name], flush=True)
    json.dump(out, open("../results/curve_v1.json", "w"))
