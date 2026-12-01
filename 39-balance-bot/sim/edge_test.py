import numpy as np, brains as B, world as W, time
E = 0.25
imps = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
for b in [B.LQR(), B.LQR(q=(40.0, 1.0, 40.0, 2.0)), B.MPC(edge=E, plan_dt=0.02, horizon=40)]:
    t0 = time.time()
    res = {i: round(float(np.mean([not W.run(b, 4.0, pushes=[(0.5, i)], seed=s, edge=E)["fell"] for s in range(3)])), 2) for i in imps}
    xs = {i: round(max(abs(r[3]) for r in W.run(b, 4.0, pushes=[(0.5, i)], seed=0, edge=E)["trace"]), 2) for i in [0.3, 0.5]}
    print(b.name, getattr(b, 'pdt', ''), res, "max x", xs, "wall", round(time.time() - t0), flush=True)
