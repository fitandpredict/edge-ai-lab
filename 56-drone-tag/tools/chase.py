"""How does Red lose at the ceiling, and how does it make the tag later? Run from 56-drone-tag/ with the env vars in RESULTS.md: python code/tools/chase.py"""
import sys; sys.path.insert(0,"code/tools"); sys.argv=["x","x","code/results/runs/fair"]
from pathlib import Path
import matches as M, tag_env as E, numpy as np
run=Path("code/results/runs/fair")
for i in (0,1,2,4,6,7,9,13,20):
    b,st,pil=M.load(run/f"snap_{i:02d}.npz"); ev,t,tr=M.play(M.ours(b[0]),M.ours(b[1]),pil,512,11,True)
    ev,t=np.asarray(ev),np.asarray(t); P,V=np.asarray(tr[0]),np.asarray(tr[2]); n=np.arange(512); k=np.minimum((t/E.DT).round().astype(int)-1,E.H-1); e=P[n,k]
    c=ev==2; g=ev==1; out=[f"{st/1e6:.0f}M median round {np.median(t):.1f}s tag {g.mean():.0%} chCrash {c.mean():.0%} ruCrash {(ev==3).mean():.0%} surv {(ev==4).mean():.0%}"]
    if c.sum(): out.append(f"chaser crash on ceiling {np.mean(e[c,0,2]>E.ZHI-.03):.0%} wall {np.mean(np.abs(e[c,0,:2]).max(1)>E.HALF-.03):.0%} floor {np.mean(e[c,0,2]<.1):.0%}")
    if g.sum()>5:
        rel=np.linalg.norm(V[:,:,0],axis=-1); before=[np.median(rel[n[g],np.maximum(k[g]-d,0)]) for d in (50,30,20,10,0)]
        dz=e[g,1,2]-e[g,0,2]; dz5=P[n[g],np.maximum(k[g]-50,0),1,2]-P[n[g],np.maximum(k[g]-50,0),0,2]
        vz=[np.median(V[n[g],np.maximum(k[g]-d,0),0,2]) for d in (50,30,20,10,0)]
        out.append(f"tag: red speed .5/.3/.2/.1/0s before {np.round(before,1)} climb {np.round(vz,1)} red below by {np.median(dz5):.2f} m half a second before, {np.median(dz):.2f} at tag; runner height {np.median(e[g,1,2]):.2f}")
    live=(np.arange(E.H)[None]*E.DT<t[:,None])&(np.arange(E.H)[None]>100); v=V[:,:,1,:2]; sp=np.linalg.norm(v,axis=-1)
    d=np.linalg.norm(P[:,:,0]-P[:,:,1],axis=-1)
    if live.sum(): out.append(f"runner horizontal speed median {np.median(sp[live]):.1f}, gap median {np.median(d[live]):.1f}")
    print(" | ".join(out),flush=True)
