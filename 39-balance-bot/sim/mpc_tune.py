import numpy as np, brains as B, world as W, time, sys
cfgs = {
 "fb": {},
 "fb_sig.08": dict(sigma=0.08),
 "fb_sig.3": dict(sigma=0.3),
 "fb_pdt.02": dict(plan_dt=0.02, horizon=30),
}
for name, kw in cfgs.items():
    b = B.MPC(**kw); t0 = time.time()
    res = {i: round(float(np.mean([not W.run(b, 3.0, pushes=[(0.5, i)], seed=s)["fell"] for s in range(3)])),2) for i in [0.4, 0.8, 0.9, 1.0, 1.1, 1.2]}
    print(name, res, "ms", round(np.median(b.ms), 2), "wall", round(time.time() - t0), flush=True)
