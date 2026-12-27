"""Data for the flat (2D) beats -> video/three/games/{mind,wall,lazy}.bin/json and results.json. Run from 56-drone-tag/."""
import os, sys, json
from pathlib import Path
C = Path(__file__).resolve().parent.parent; R = C/"results/runs"; OUT = C.parent/"video/three/games"; os.environ.update(TAG_HALF="3", TAG_ZHI="3", CHASER_MAX="0.85"); sys.argv = ["x"]; sys.path.insert(0, str(C/"tools"))
import matches as M, tag_env as E, jax, jax.numpy as jnp, numpy as np
# mind: Blue's real inputs, both hidden layers and four motor powers through one recorded round (chase, round 0)
b = M.load(R/"fair/snap_20.npz")[0]
def layers(p, o):
    pi, s = p; x = jnp.clip((o-s["m"])/jnp.sqrt(s["v"]+1e-6), -8, 8); out = [x]
    for W, c in pi[:-1]: x = jax.nn.swish(x@W+c); out.append(x)
    return jnp.concatenate(out + [(jnp.tanh(x@pi[-1][0]+pi[-1][1])+1)/2])
def run(key):
    def f(g, _):
        o = E.observe(g); a = jnp.stack([M.net(*b[0], o[0]), M.net(*b[1], o[1])]); return E.step(g, a, False)[0], (o[1], layers(b[1], o[1]), jnp.concatenate([g.d.p, g.d.q], 1))
    return jax.lax.scan(f, E.reset(key, False), None, 900)[1]
want = json.loads((OUT/"chase.json").read_text()); z = np.fromfile(OUT/"chase.bin", "<f4").reshape(want["shape"])[0]
keys = jax.random.split(jax.random.PRNGKey(21), 256); st = jax.vmap(lambda k: E.reset(jax.random.split(k)[0], False).d.p)(keys); i = int(np.abs(np.asarray(st)-z[0, :, :3]).sum((1, 2)).argmin())
o, L, P = map(np.asarray, jax.jit(run)(jax.random.split(keys[i])[0])); print("mind is the same round as chase 0:", np.abs(P[:900, :, :3]-z[1:901, :, :3]).max().round(4), np.abs(P[1:900, :, :3]-z[:899, :, :3]).max().round(6))
np.concatenate([o, L], 1).astype("<f4").tofile(OUT/"mind.bin"); (OUT/"mind.json").write_text(json.dumps(dict(shape=[900, 34+34+64+64+4], order="raw inputs 34, scaled inputs 34, layer 64, layer 64, motor powers 4", how="Blue's brain through chase round 0")))
# wall: seen from above, 20 a second, x y of both drones. lazy: Red only hovers
hover = lambda o, g, i, k: M.ep27()(o.at[27:30].set(0.0), g, i, k)
for nm, run_, sd, ch, n in (("wall", "fair/snap_20", 77, None, 160), ("lazy", "idle_s1/final", 77, hover, 40)):
    q = M.load(R/f"{run_}.npz")[0]; ev, t, tr = M.play(ch or M.ours(q[0]), M.ours(q[1]), False, n, sd, True); a = np.asarray(tr[0])[:, ::5, :, :2].astype("<f4"); a.tofile(OUT/f"{nm}.bin"); (OUT/f"{nm}.json").write_text(json.dumps(dict(shape=list(a.shape), hz=20, t=np.asarray(t).round(2).tolist(), end=np.asarray(ev).tolist(), how=f"{run_} seed {sd}, first {n} rounds"))); print(nm, a.shape)
q = M.load(R/"idle_s1/final.npz")[0]; ev, t, _ = M.play(M.ours(q[0]), M.ours(q[1]), False, 512, 11); ev = np.asarray(ev); red = np.isin(ev, (1, 3)); print("red wins", red.mean().round(3))
al, ai, cm = (json.loads((C/"results"/f).read_text()) for f in ("alone.json", "alone_idle.json", "chip_match.json"))
(OUT/"results.json").write_text(json.dumps(dict(alone={k: [v["rival"]["crash_pct"], v["hovers"]["crash_pct"]] for k, v in al.items()}, fixed={k: v["hovers"]["crash_pct"] for k, v in ai.items()}, chip=cm["games"], field=red.astype(int).tolist(), field_how="idle_s1, 512 rounds, seed 11")))
