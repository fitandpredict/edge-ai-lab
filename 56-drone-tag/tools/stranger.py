"""How do our brains do against a drone they never trained with (episode 27's fly-to-a-point brain)?
python tools/stranger.py results/runs/fair   (512 games each)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv.insert(1, "x")
import matches as M, tag_env as E, numpy as np
S = sorted(Path(sys.argv[2]).glob("snap_*.npz"))
for f in [S[i] for i in (4, 7, 9, 13, 17, len(S)-1) if i < len(S)]:
    b, st, pil = M.load(f); ev, t, tr = M.play(M.ep27(), M.ours(b[1]), pil, 512, 21, True); ev = np.asarray(ev); T = np.asarray(t); P = np.asarray(tr[0])
    e = P[np.arange(512), np.minimum((T/E.DT).round().astype(int)-1, E.H-1)]; c = np.where(ev == 3)[0]; gap = np.linalg.norm(e[c, 0]-e[c, 1], axis=1)
    o, u, _ = M.play(M.ours(b[0]), M.ours(b[1]), pil, 512, 21); o = np.asarray(o)
    print(f"{st/1e6:4.0f}M runner vs STRANGER: tagged {100*(ev==1).mean():.0f}% crashed {100*(ev==3).mean():.0f}% lived {100*np.isin(ev,(2,4)).mean():.0f}%, crash at median {np.median(T[c]) if len(c) else 0:.1f} s, "
          f"chaser {np.median(gap) if len(c) else 0:.1f} m away, wall {100*np.mean(np.abs(e[c,1,:2]).max(1)>E.HALF-.03) if len(c) else 0:.0f}% ceiling {100*np.mean(e[c,1,2]>E.ZHI-.03) if len(c) else 0:.0f}% floor {100*np.mean(e[c,1,2]<.1) if len(c) else 0:.0f}% | vs its own rival: tagged {100*(o==1).mean():.0f}% crashed {100*(o==3).mean():.0f}% lived {100*np.isin(o,(2,4)).mean():.0f}%", flush=True)
