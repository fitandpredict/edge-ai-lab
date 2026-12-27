"""What does each stage do? python tools/habits.py results/runs/fair  (512 games per stage, same-stage opponents)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv.insert(1, "x")
import matches as M, tag_env as E, numpy as np
run = Path(sys.argv[2]); S = sorted(run.glob("snap_*.npz"))
print(f"arena {2*E.HALF:.0f} m wide, {E.ZHI} m high. After the first second of each round:")
for f in [S[i] for i in np.unique(np.linspace(2, len(S)-1, 9).round().astype(int))]:
    b, st, pil = M.load(f); ev, t, tr = M.play(M.ours(b[0]), M.ours(b[1]), pil, 512, 11, True)
    P, V = np.asarray(tr[0]), np.asarray(tr[2]); T = np.asarray(t); live = (np.arange(E.H)[None]*E.DT < T[:, None]) & (np.arange(E.H)[None] > 100)
    ev = np.asarray(ev); sp = np.linalg.norm(V, axis=-1); z = P[:, :, 1, 2][live]; cr = np.where(ev == 2)[0]; e = P[np.arange(len(T)), np.minimum((T/E.DT).round().astype(int)-1, E.H-1)]
    wall = np.mean(np.abs(e[cr, 0, :2]).max(1) > E.HALF-.03) if len(cr) else 0; ceil = np.mean(e[cr, 0, 2] > E.ZHI-.03) if len(cr) else 0
    print(f"{st/1e6:5.0f}M runner height {z.mean():.2f} m, top 50 cm {100*(z > E.ZHI-.5).mean():3.0f}% of the time | speed (95th pct) chaser {np.percentile(sp[:, :, 0][live], 95):.1f}, runner {np.percentile(sp[:, :, 1][live], 95):.1f} m/s | "
          f"tag {100*(ev==1).mean():.0f}% survive {100*(ev==4).mean():.0f}% chaser crash {100*(ev==2).mean():.0f}% (wall {100*wall:.0f}, ceiling {100*ceil:.0f}) runner crash {100*(ev==3).mean():.0f}% | last-second tags (9 s+) {((ev==1)&(T>=9)).sum()}", flush=True)
