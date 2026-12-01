import numpy as np, brains as B, world as W, time
leans = [0.3, 0.45, 0.6, 0.75, 0.9, 1.1, 1.3]
def up(b, a):  # recovered = |pitch| < 0.05 for the last second
    tr = np.array(W.run(b, 4.0, start_pitch=a, seed=0)["trace"])
    return len(tr) == 400 and np.abs(tr[-100:, 1]).max() < 0.05
for b in [B.LQR(), B.MPC(plan_dt=0.02, horizon=40), B.MPC(plan_dt=0.02, horizon=60, feedback=False, sigma=0.3)]:
    t0 = time.time()
    print(b.name, getattr(b, 'h', ''), {a: up(b, a) for a in leans}, "wall", round(time.time() - t0), flush=True)
