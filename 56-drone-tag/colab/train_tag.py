"""Self-play PPO for drone tag: a chaser and a runner learn at the same time.

  python train_tag.py --name open --iters 1500            # empty arena
  python train_tag.py --name pillars --iters 1500 --pillars --init runs/open/final.npz

Half the games are newest against newest. The rest pit each newest brain against an OLD version of its rival,
so neither forgets how to beat last hour's tricks.
--strangers: one block of the runner's games is against episode 27's fly-to-a-point brain instead, aiming
straight at it or up to 0.4 s ahead, at different speeds (a slightly different stranger in every game).
--idle: that block's chaser only hovers and never chases. Writes runs/<name>/progress.jsonl, snap_XX.npz, final.npz.
"""
import argparse, functools, json, time
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np
import tag_env as E


def init_net(key, sizes, last):
    ks = jax.random.split(key, len(sizes)-1); out = []
    for i, k in enumerate(ks):
        W = jax.nn.initializers.orthogonal(last if i == len(ks)-1 else 1.414)(k, (sizes[i], sizes[i+1]))
        out.append((W, jnp.zeros(sizes[i+1])))
    return out


def mlp(net, x):
    for W, b in net[:-1]: x = jax.nn.swish(x @ W + b)
    return x @ net[-1][0] + net[-1][1]


def new_agent(key, hidden):
    a, b = jax.random.split(key)
    pi = init_net(a, [E.OBS, hidden, hidden, 4], 0.01); pi[-1] = (pi[-1][0], pi[-1][1] + 0.11)   # start near hover
    return dict(pi=pi, vf=init_net(b, [E.OBS, 256, 256, 1], 1.0), ls=jnp.full(4, -0.7))


def norm(s, o): return jnp.clip((o - s["m"]) / jnp.sqrt(s["v"] + 1e-6), -8, 8)
def mean_act(pol, o): return jnp.tanh(mlp(pol["pi"], norm(pol["s"], o)))
def logp(mu, ls, a): return (-0.5*((a-mu)/jnp.exp(ls))**2 - ls - 0.919).sum(-1)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True); a.add_argument("--iters", type=int, default=1500)
    a.add_argument("--envs", type=int, default=4096); a.add_argument("--hidden", type=int, default=64)
    a.add_argument("--T", type=int, default=32); a.add_argument("--snaps", type=int, default=30)
    a.add_argument("--lr", type=float, default=3e-4); a.add_argument("--seed", type=int, default=1)
    a.add_argument("--pillars", action="store_true"); a.add_argument("--strangers", action="store_true"); a.add_argument("--idle", action="store_true"); a.add_argument("--init"); a.add_argument("--std", type=float, default=0.0); a.add_argument("--out", default="runs")
    A = a.parse_args(); out = Path(A.out)/A.name; out.mkdir(parents=True, exist_ok=True)
    (out/"arena.json").write_text(json.dumps(E.CFG))
    C, n = 8, A.envs//8                                  # 8 blocks of games; see the blocks below
    pil = jnp.array(A.pillars); gam, lam = 0.995, 0.95
    USE = jnp.array([[1,1,1,1,1,1,0,0], [1,1,1,1,0,0,1,1]], bool)  # which blocks train chaser / runner

    key = jax.random.PRNGKey(A.seed); key, k1, k2, k3 = jax.random.split(key, 4)
    stat = lambda: dict(m=jnp.zeros(E.OBS), v=jnp.ones(E.OBS), n=jnp.array(1e-2))
    agents = [dict(new_agent(k, A.hidden), s=stat()) for k in (k1, k2)]
    if A.init:
        z = np.load(A.init, allow_pickle=True)
        agents = jax.tree.map(jnp.asarray, z["agents"].tolist())
        if A.std: agents = [dict(x, ls=jnp.full(4, jnp.log(A.std))) for x in agents]      # start experimenting again
    strip = lambda ag: dict(pi=ag["pi"], s=ag["s"], ls=ag["ls"])
    learn = lambda ag: {k: ag[k] for k in ("pi", "vf", "ls")}
    opt = [dict(m=jax.tree.map(jnp.zeros_like, learn(x)), v=jax.tree.map(jnp.zeros_like, learn(x)), t=jnp.zeros(())) for x in agents]
    games = jax.vmap(jax.vmap(E.reset, (0, None)), (0, None))(jax.random.split(k3, (C, n)), pil)
    vobs = jax.vmap(jax.vmap(E.observe)); vstep = jax.vmap(jax.vmap(E.step, (0, 0, None)), (0, 0, None))
    vreset = jax.vmap(jax.vmap(E.reset, (0, None)), (0, None))
    value = lambda ag, o: mlp(ag["vf"], norm(ag["s"], o))[..., 0]

    if A.strangers or A.idle:
        z = np.load(Path(E.__file__).parent/"brains_ep27/main.npz")
        zm, zs, zL = jnp.array(z["obs_mean"]), jnp.array(z["obs_std"]), [(jnp.array(z[f"W{i}"]), jnp.array(z[f"b{i}"])) for i in range(int(z["n_layers"]))]
        kq = jax.random.split(jax.random.PRNGKey(99)); lead = jax.random.uniform(kq[0], (n, 1), maxval=0.4); reach = jax.random.uniform(kq[1], (n, 1), minval=0.5, maxval=1.0)

    def stranger(o):
        err = (0.0 if A.idle else 1.0)*(o[:, 27:30] + lead*o[:, 30:33]); err = err*jnp.minimum(1, reach/(jnp.linalg.norm(err, axis=1, keepdims=True)+1e-6))
        return jnp.tanh(mlp(zL, (jnp.concatenate([err, o[:, 3:27]], 1) - zm)/zs))

    def rollout(agents, old, games, key):
        cur = [strip(x) for x in agents]
        stack = lambda xs: jax.tree.map(lambda *y: jnp.stack(y), *xs)
        pol = [stack([cur[0]]*6 + [old[0][0], old[0][1]]), stack([cur[1]]*4 + [old[1][0], old[1][1]] + [cur[1]]*2)]

        def one(c, k):
            g = c; o = vobs(g); ka, kr = jax.random.split(k); kk = jax.random.split(ka, 2)
            acts, lps = [], []
            for i in (0, 1):
                mu = jax.vmap(mean_act)(pol[i], o[:, :, i]); ls = pol[i]["ls"][:, None]
                x = mu + jnp.exp(ls)*jax.random.normal(kk[i], mu.shape); acts.append(x); lps.append(logp(mu, ls, x))
            if A.strangers or A.idle: acts[0] = acts[0].at[7].set(stranger(o[7, :, 0]))   # block 7 never trains the chaser
            act = jnp.stack(acts, 2)
            g2, r, done, tout, ev = vstep(g, jnp.clip(act, -1, 1), pil)
            o2 = vobs(g2); boot = jnp.stack([value(agents[i], o2[:, :, i]) for i in (0, 1)], -1)
            r = r + gam*boot*tout[..., None]
            fresh = vreset(jax.random.split(kr, (C, n)), pil)
            pick = lambda x, y: jnp.where(done.reshape(done.shape + (1,)*(x.ndim-2)), x, y)
            dist = jnp.linalg.norm(o2[:, :, 0, 27:30], axis=-1)
            return jax.tree.map(pick, fresh, g2), dict(o=o, a=act, lp=jnp.stack(lps, -1), r=r*0.2, d=done, ev=ev, t=g2.t, dist=dist)
        games, tr = jax.lax.scan(one, games, jax.random.split(key, A.T))
        return games, tr, vobs(games)

    def update(ag, op, o, act, lp, r, done, last_o, use, key):
        T = o.shape[0]
        # running mean/variance of what this drone sees
        s = ag["s"]; fo = o[:, use].reshape(-1, E.OBS); bn = fo.shape[0]
        bm, bv = fo.mean(0), fo.var(0); tot = s["n"]+bn; dl = bm-s["m"]
        s_new = dict(m=s["m"]+dl*bn/tot, v=(s["v"]*s["n"]+bv*bn+dl**2*s["n"]*bn/tot)/tot, n=jnp.minimum(tot, 5e7))
        v = value(ag, o); vl = value(ag, last_o)
        def back(c, x):
            adv, nv = c; vt, rt, dt = x
            de = rt + gam*nv*(1-dt) - vt; adv = de + gam*lam*(1-dt)*adv
            return (adv, vt), adv
        _, adv = jax.lax.scan(back, (jnp.zeros_like(vl), vl), (v, r, done.astype(jnp.float32)), reverse=True)
        flat = lambda x: x[:, use].reshape((-1,)+x.shape[3:])
        data = (norm(s, flat(o)), flat(act), flat(lp), flat(adv), flat(adv+v)); N = data[0].shape[0]

        def loss(p, b):
            ob, ac, l0, ad, ret = b; ad = (ad-ad.mean())/(ad.std()+1e-6)
            mu = jnp.tanh(mlp(p["pi"], ob)); ra = jnp.exp(logp(mu, p["ls"], ac)-l0)
            return (-jnp.minimum(ra*ad, jnp.clip(ra, .8, 1.2)*ad).mean() + 0.5*((mlp(p["vf"], ob)[:, 0]-ret)**2).mean()
                    - 1e-3*p["ls"].sum())

        def mb(c, idx):
            p, op = c; g = jax.grad(loss)(p, jax.tree.map(lambda x: x[idx], data))
            gn = jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(g))); g = jax.tree.map(lambda x: x*jnp.minimum(1, 1/(gn+1e-9)), g)
            t = op["t"]+1; m = jax.tree.map(lambda a, b: .9*a+.1*b, op["m"], g); vv = jax.tree.map(lambda a, b: .999*a+.001*b*b, op["v"], g)
            p = jax.tree.map(lambda x, a, b: x - A.lr*(a/(1-.9**t))/(jnp.sqrt(b/(1-.999**t))+1e-8), p, m, vv)
            p["ls"] = jnp.clip(p["ls"], -2.5, 0.0)
            return (p, dict(m=m, v=vv, t=t)), None
        idx = jnp.concatenate([jax.random.permutation(k, N)[:N//16*16].reshape(16, -1) for k in jax.random.split(key, 4)])
        (p, op), _ = jax.lax.scan(mb, (learn(ag), op), idx)
        return dict(p, s=s_new), op

    use_np = np.asarray(USE)

    @jax.jit
    def iteration(agents, opt, old, games, key):
        kr, k0, k1 = jax.random.split(key, 3)
        games, tr, lo = rollout(agents, old, games, kr)
        na, no = [], []
        for i, k in ((0, k0), (1, k1)):
            x, y = update(agents[i], opt[i], tr["o"][:, :, :, i], tr["a"][:, :, :, i], tr["lp"][..., i], tr["r"][..., i],
                          tr["d"], lo[:, :, i], np.where(use_np[i])[0], k)
            na.append(x); no.append(y)
        ev = tr["ev"][:, :4]                              # newest against newest only
        cnt = jnp.array([(ev == j).sum() for j in range(1, 5)])
        tagt = jnp.where(ev == 1, tr["t"][:, :4], 0).sum() * E.DT / jnp.maximum(cnt[0], 1)
        return na, no, games, dict(cnt=cnt, tag_s=tagt, len_s=(jnp.where(ev > 0, tr["t"][:, :4], 0).sum()*E.DT/jnp.maximum(cnt.sum(), 1)),
                                   std=jnp.stack([jnp.exp(x["ls"]).mean() for x in na]))

    save = lambda f, it: np.savez(f, agents=np.array(jax.tree.map(np.asarray, agents), dtype=object), it=it, steps=it*A.envs*A.T, pillars=A.pillars)
    pool = [[strip(agents[0])]*2, [strip(agents[1])]*2]
    every = max(1, A.iters//A.snaps); logf = (out/"progress.jsonl").open("w"); rng = np.random.default_rng(A.seed)
    save(out/"snap_00.npz", 0); acc = np.zeros(4); t0 = time.monotonic(); sn = 0; le = max(1, every//2)
    for it in range(1, A.iters+1):
        key, k = jax.random.split(key)
        old = [[pool[i][j] for j in rng.integers(0, len(pool[i]), 2)] for i in (0, 1)]
        agents, opt, games, m = iteration(agents, opt, old, games, k)
        acc += np.asarray(m["cnt"])
        if it % 25 == 0:
            for i in (0, 1): pool[i].append(strip(agents[i]))
        if it % le == 0 or it == 1:
            f = acc/max(acc.sum(), 1)
            row = dict(it=it, steps=it*A.envs*A.T, wall_s=round(time.monotonic()-t0, 1), games=int(acc.sum()), tag=round(f[0], 3), chaser_crash=round(f[1], 3),
                       runner_crash=round(f[2], 3), runner_survives=round(f[3], 3), tag_s=round(float(m["tag_s"]), 2), round_s=round(float(m["len_s"]), 2), std=[round(float(x), 2) for x in m["std"]])
            logf.write(json.dumps(row)+"\n"); logf.flush(); print(json.dumps(row), flush=True); acc[:] = 0
        if it % every == 0: sn += 1; save(out/f"snap_{sn:02d}.npz", it)
    save(out/"final.npz", A.iters)
    print(json.dumps(dict(done=A.name, wall_s=round(time.monotonic()-t0, 1), device=str(jax.devices()[0]), jax=jax.__version__)), flush=True)


if __name__ == "__main__": main()
