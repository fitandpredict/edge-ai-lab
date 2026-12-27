"""Play saved brains against each other (no training noise) and draw what happened.

  python tools/matches.py table  results/runs/open            # every chaser stage against every runner stage
  python tools/matches.py ep27   results/runs/open            # episode 27's fly-to-a-point brain as chaser, and as runner
  python tools/matches.py draw   results/runs/open out.png    # paths of a few games per stage, from above and the side
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"sim"))
_c = Path(sys.argv[2])/"arena.json" if len(sys.argv) > 2 else None      # play in the arena these brains trained in
if _c and _c.exists(): os.environ.update({k: str(v) for k, v in json.loads(_c.read_text()).items()})
import jax, jax.numpy as jnp, numpy as np
import tag_env as E


def net(pi, s, o):
    x = jnp.clip((o - s["m"]) / jnp.sqrt(s["v"] + 1e-6), -8, 8)
    for W, b in pi[:-1]: x = jax.nn.swish(x @ W + b)
    return jnp.tanh(x @ pi[-1][0] + pi[-1][1])


def load(f):
    z = np.load(f, allow_pickle=True); ag = z["agents"].tolist()
    return [jax.tree.map(jnp.asarray, (a["pi"], a["s"])) for a in ag], int(z["steps"]), bool(z["pillars"])


def ours(b): return lambda o, g, i, key: net(b[0], b[1], o)


def ep27(waypoints=False):
    z = np.load(Path(__file__).resolve().parent.parent/"sim/brains_ep27/main.npz")
    m, s = jnp.array(z["obs_mean"]), jnp.array(z["obs_std"]); L = [(jnp.array(z[f"W{i}"]), jnp.array(z[f"b{i}"])) for i in range(int(z["n_layers"]))]
    def act(o, g, i, key):
        if waypoints:                                        # a new random target every 1.5 s
            k = jax.random.fold_in(key, g.t // 150); lim = jnp.array([1.6, 1.6, .6])
            tgt = jax.random.uniform(k, (3,), minval=-lim, maxval=lim) + jnp.array([0, 0, 1.1]); err = tgt - g.d.p[i]
        else: err = o[27:30]
        err = err*jnp.minimum(1, 1/(jnp.linalg.norm(err)+1e-6))
        x = (jnp.concatenate([err, o[3:27]]) - m)/s
        for W, b in L[:-1]: x = jax.nn.swish(x @ W + b)
        return jnp.tanh(x @ L[-1][0] + L[-1][1])
    return act


def play(ch, ru, pillars, n=256, seed=0, keep=False):
    pil = jnp.array(pillars)
    def game(key):
        k0, kr = jax.random.split(key)
        def one(c, _):
            g, ev = c; o = E.observe(g); live = ev == 0
            a = jnp.stack([ch(o[0], g, 0, kr), ru(o[1], g, 1, kr)])
            g2, _, _, _, e = E.step(g, a, pil)
            g3 = jax.tree.map(lambda x, y: jnp.where(live, x, y), g2, g)
            return (g3, jnp.where(live, e, ev)), (g3.d.p, g3.d.q, g3.d.v) if keep else None
        (g, ev), tr = jax.lax.scan(one, (E.reset(k0, pil), jnp.array(0)), None, E.H)
        return ev, g.t*E.DT, tr
    return jax.jit(jax.vmap(game))(jax.random.split(jax.random.PRNGKey(seed), n))


def line(ev, t):
    ev, t = np.asarray(ev), np.asarray(t); f = [(ev == i).mean() for i in (1, 2, 3, 4)]
    return dict(tag=f[0], chaser_crash=f[1], runner_crash=f[2], survives=f[3], tag_s=float(np.median(t[ev == 1])) if f[0] else None)


def main():
    cmd, run = sys.argv[1], Path(sys.argv[2]); snaps = sorted(run.glob("snap_*.npz"))
    if cmd == "table":
        pickd = [snaps[i] for i in np.unique(np.linspace(0, len(snaps)-1, 7).round().astype(int))]
        B = [load(f) for f in pickd]; pil = B[0][2]; res = []
        print("runner wins % (survived, or the chaser crashed). rows: chaser stage, columns: runner stage; millions of practice steps")
        print("        " + "".join(f"{b[1]/1e6:8.0f}" for b in B))
        for c in B:
            row = [line(*play(ours(c[0][0]), ours(r[0][1]), pil)[:2]) for r in B]; res.append(row)
            print(f"{c[1]/1e6:8.0f}" + "".join(f"{100*(x['survives']+x['chaser_crash']):8.0f}" for x in row), flush=True)
        (run/"table.json").write_text(json.dumps(dict(steps=[b[1] for b in B], rows=res), indent=1))
        for b, x in zip(B, [res[i][i] for i in range(len(B))]): print(f"{b[1]/1e6:6.0f}M same stage:", {k: (round(v, 2) if v is not None else None) for k, v in x.items()})
    elif cmd == "ep27":
        b, _, pil = load(snaps[-1] if len(sys.argv) < 4 else sys.argv[3])
        for name, c, r in (("ep27 chases a waypoint flyer", ep27(), ep27(True)), ("ep27 chases our runner", ep27(), ours(b[1])),
                           ("our chaser, waypoint flyer", ours(b[0]), ep27(True)), ("ours against ours", ours(b[0]), ours(b[1]))):
            print(f"{name:30}", {k: (round(v, 2) if v is not None else None) for k, v in line(*play(c, r, pil, 512)[:2]).items()}, flush=True)
    else:
        from PIL import Image, ImageDraw
        pickd = [snaps[i] for i in np.linspace(1, len(snaps)-1, 5).round().astype(int)]; W = 300
        im = Image.new("RGB", (W*4, (W+165)*5), "white"); d = ImageDraw.Draw(im)
        for r, f in enumerate(pickd):
            b, st, pil = load(f); ev, t, tr = play(ours(b[0]), ours(b[1]), pil, 4, 5, True); P = np.asarray(tr[0]); y0 = r*(W+165)
            for g in range(4):
                x0 = g*W; T = int(round(float(t[g])/E.DT)); s = (W-20)/(2*E.HALF)
                d.rectangle([x0+10, y0+20, x0+W-10, y0+W], outline="black"); d.rectangle([x0+10, y0+W+5, x0+W-10, y0+W+5+E.ZHI*s], outline="gray")
                if pil:
                    for q in np.asarray(E.PILLARS): X, Y = x0+10+(q[0]+E.HALF)*s, y0+20+(E.HALF-q[1])*s; d.ellipse([X-10, Y-10, X+10, Y+10], fill="gray")
                for i, c in ((0, "red"), (1, "blue")):
                    p = P[g, :T, i]; a = [(x0+10+(q[0]+E.HALF)*s, y0+20+(E.HALF-q[1])*s) for q in p]; z = [(x0+10+(q[0]+E.HALF)*s, y0+W+5+(E.ZHI-q[2])*s) for q in p]
                    if len(a) > 1: d.line(a, fill=c, width=2); d.line(z, fill=c, width=1); d.ellipse([a[0][0]-4, a[0][1]-4, a[0][0]+4, a[0][1]+4], fill=c)
                d.text((x0+12, y0+6), f"{st/1e6:.0f}M  {['?','TAG','chaser crash','runner crash','SURVIVED'][int(ev[g])]} {float(t[g]):.1f}s", fill="black")
        im.save(sys.argv[3])


if __name__ == "__main__": main()
