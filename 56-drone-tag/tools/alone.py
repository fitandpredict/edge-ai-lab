"""Does a runner crash more when nobody chases it? Same 1,024 starts, own rival against a chaser that only hovers.
Rounds against a hoverer last longer, so compare crashes per 10 seconds of flying, not per round.
python tools/alone.py results/alone.json fair fair_s2 ..."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); R = Path(__file__).resolve().parent.parent/"results/runs"
out, names = sys.argv[1], sys.argv[2:]; sys.argv = ["x", "x", str(R/names[0])]
import matches as M, tag_env as E, numpy as np
hover = lambda o, g, i, k: M.ep27()(o.at[27:30].set(0.0), g, i, k); res = {}; N = 1024
for n in names:
    b = M.load(R/n/"final.npz")[0]; res[n] = {}
    for c, f in (("rival", M.ours(b[0])), ("hovers", hover)):
        ev, t, tr = M.play(f, M.ours(b[1]), False, N, 55, True); ev, t, P = np.asarray(ev), np.asarray(t), np.asarray(tr[0])
        w = ev == 3; e = P[np.arange(N), np.minimum((t/E.DT).round().astype(int)-1, E.H-1)]; r = e[w, 1]
        res[n][c] = d = dict(crash_pct=round(100*w.mean()), crashes_per_10s=round(10*w.sum()/t.sum(), 2), median_s=round(float(np.median(t[w])), 1), gap_m=round(float(np.median(np.linalg.norm(e[w, 0]-r, axis=1))), 1),
            wall=round(100*np.mean(np.abs(r[:, :2]).max(1) > E.HALF-.05)), floor=round(100*np.mean(r[:, 2] < .1)), ceiling=round(100*np.mean(r[:, 2] > E.ZHI-.05)), chaser_moved_m=round(float(np.median(np.linalg.norm(e[:, 0]-P[:, 0, 0], axis=1))), 2), chaser_crash_pct=round(100*(ev == 2).mean()))
        print(f"{n:9} {c:7}", d, flush=True)
Path(out).write_text(json.dumps(res, indent=1))
