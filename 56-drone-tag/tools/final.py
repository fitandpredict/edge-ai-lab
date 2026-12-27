"""The best-of-five final (seeds 0 to 3, decided after four rounds): save every position and say what happens.
python tools/final.py results/runs/idle_s1   writes results/final_rounds.npz, results/final.txt and results/preview_final.mp4"""
import sys, os, json
from pathlib import Path
run = Path(sys.argv[1]); sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = ["x", str(run), "results/preview_final.mp4", "1", "2", "3", "4"]
import render_game as G, matches as M, tag_env as E, jax, jax.numpy as jnp, numpy as np
b, st, pil = M.load(run/"final.npz"); P = jnp.array(pil); L = []
net = jax.jit(lambda o: jnp.stack([M.net(b[0][0], b[0][1], o[0]), M.net(b[1][0], b[1][1], o[1])]))
see, step, reset = jax.jit(E.observe), jax.jit(E.step), jax.jit(E.reset); games = {}
for s in range(4):
    g = reset(jax.random.PRNGKey(s), P); ev = 0; p, q = [], []
    while ev == 0: p.append(np.asarray(g.d.p)); q.append(np.asarray(g.d.q)); g, _, _, _, e = step(g, net(see(g)), P); ev = int(e)
    p.append(np.asarray(g.d.p)); q.append(np.asarray(g.d.q)); p, q = np.array(p), np.array(q); t = float(g.t)*E.DT; games[str(s+1)] = (ev, t, p, q)
    gap = np.linalg.norm(p[:, 0]-p[:, 1], axis=-1); v = np.linalg.norm(np.diff(p, axis=0), axis=-1)/E.DT; k = 0 if ev == 2 else 1; e = p[-1, k]
    where = "wall" if abs(e[:2]).max() > E.HALF-.05 else "ceiling" if e[2] > E.ZHI-.05 else "floor" if e[2] < .1 else "open air"
    L.append(f"round {s+1}: {['?','TAG','red crashes','blue crashes','blue survives'][ev]} at {t:.2f} s, at the {where}, height {e[2]:.2f} m | gap at start {gap[0]:.1f}, closest {gap.min():.2f} at {gap.argmin()*E.DT:.2f} s, end {gap[-1]:.2f} | near misses under 40 cm {int(((gap[1:-1]<.4)&(gap[1:-1]<gap[:-2])&(gap[1:-1]<=gap[2:])).sum())} | top speed red {v[:,0].max():.1f} blue {v[:,1].max():.1f} | blue in top 50 cm {100*np.mean(p[:,1,2]>E.ZHI-.5):.0f}%"); print(L[-1], flush=True)
Path("results/final.txt").write_text("\n".join(L)+"\n"); np.savez_compressed("results/final_rounds.npz", **{f"p{k}": v[2] for k, v in games.items()}, **{f"q{k}": v[3] for k, v in games.items()})
it = iter(games.values()); G.M.load = lambda f: ((b[0], b[1]), st, pil)
def play(*a):
    ev, t, p, q = next(it); n = 64
    return np.full(n, ev), np.full(n, t), [np.broadcast_to(p, (n, *p.shape)), np.broadcast_to(q, (n, *q.shape))]
G.M.play = play; G.main()
