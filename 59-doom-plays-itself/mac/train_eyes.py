"""Trains Eyes. It sees only the picture (the OLED's dots, or greys) and remembers its last eight looks and button presses.
python mac/train_eyes.py copy     OUT.pt MINUTES [--start NET.pt] [--kind dots|grey] [--width 16]     the Insider tells it what it would press
python mac/train_eyes.py practise OUT.pt MINUTES --start NET.pt                                       no teacher: only the score counts (PPO)
Practice rounds: seeds from 400000 up. Checked on 3001 to 3128. Rounds 1 to 100 are never touched here."""
import argparse, time
import numpy as np, torch, torch.nn.functional as F
from torch import nn
from many import Many, unpack
from eyes_net import Eye
SIZES, LOOKS, SMALL = (5, 3, 3, 2), 8, 48
OFFS = np.array([2, 1, 1, 0], np.int8); dev = "mps"


class Eyes(nn.Module):
    """Eye -> 48 numbers a look. Those of the last 8 looks and the last 8 presses -> which buttons to press."""
    def __init__(self, width=16, kind="dots"):
        super().__init__(); self.width, self.kind = width, kind
        self.eye = Eye(width); self.small = nn.Linear(self.eye.features, SMALL)
        self.mind = nn.Linear(LOOKS * (SMALL + 13), 96); self.press = nn.Linear(96, 13)
        self.critic = nn.Sequential(nn.Linear(LOOKS * (SMALL + 13) + 50, 128), nn.Tanh(), nn.Linear(128, 1))     # training only, never on the board
        nn.init.orthogonal_(self.press.weight, .1); nn.init.zeros_(self.press.bias)

    def look(self, x): return torch.tanh(self.small(self.eye(x)))
    def decide(self, mem): return self.press(torch.tanh(self.mind(mem)))


def one_hot(a):                                   # n x 4 buttons -> n x 13
    o = np.zeros((*a.shape[:-1], 13), np.float32); at = 0
    for k, n in enumerate(SIZES): np.put_along_axis(o[..., at:at + n], (a[..., k:k + 1] + OFFS[k]).astype(np.int64), 1, -1); at += n
    return o


def picture(m, kind): return np.packbits(unpack(m.pages), axis=2) if kind == "dots" else m.grey.copy()
def tensor(x, kind):
    x = torch.from_numpy(x).to(dev)
    if kind == "grey": return x[:, None].float() / 255
    bits = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=dev, dtype=torch.uint8)
    return ((x[..., None] & bits) > 0).float().flatten(2)[:, None]


def split(logits): return torch.split(logits, SIZES, -1)
def sample(logits, greedy=False):
    out = []
    for l in split(logits): out.append(l.argmax(-1) if greedy else (l - torch.log(-torch.log(torch.rand_like(l).clamp(1e-9, 1 - 1e-7)))).argmax(-1))
    return torch.stack(out, -1)
def logp(logits, a):
    lp = ent = 0
    for k, l in enumerate(split(logits)):
        q = F.log_softmax(l, -1); lp = lp + q.gather(-1, a[..., k:k + 1])[..., 0]; ent = ent - (q.exp() * q).sum(-1)
    return lp, ent


class Memory:
    """The last eight looks and presses of every game, empty at the start of a round."""
    def __init__(self, n): self.f = torch.zeros(n, LOOKS, SMALL, device=dev); self.a = torch.zeros(n, LOOKS, 13, device=dev)
    def look(self, f): self.f = torch.cat([self.f[:, 1:], f[:, None]], 1)
    def flat(self): return torch.cat([self.f, self.a], -1).flatten(1)
    def press(self, a, done):
        self.a = torch.cat([self.a[:, 1:], torch.from_numpy(one_hot(a)).to(dev)[:, None]], 1)
        if done.any(): d = torch.from_numpy(np.nonzero(done)[0]).to(dev); self.f[d] = 0; self.a[d] = 0


@torch.no_grad()
def check(net, m, first=3001, greedy=True):
    """One round per game. greedy: always the favourite buttons; otherwise it rolls dice weighted by how much it likes each. Mean seconds, kills."""
    net.eval(); m.reseed(first); mem = Memory(m.n); got = {}
    for _ in range(1100):
        mem.look(net.look(tensor(picture(m, net.kind), net.kind))); a = sample(net.decide(mem.flat()), greedy).cpu().numpy().astype(np.int8) - OFFS
        m.step(a); mem.press(a, m.done)
        for i in np.nonzero(m.done)[0]: got.setdefault(i, m.final[i].copy())
        if len(got) == m.n: break
    r = np.array(list(got.values())); return r[:, 0].mean() / 35, r[:, 1].mean()


def save(net, out, **more): torch.save({"net": {k: v.cpu() for k, v in net.state_dict().items()}, "width": net.width, "kind": net.kind, **more}, out)
def load(path): d = torch.load(path, weights_only=False); n = Eyes(d["width"], d["kind"]); n.load_state_dict(d["net"], strict=False); return n.to(dev)


def main():
    p = argparse.ArgumentParser(); p.add_argument("how"); p.add_argument("out"); p.add_argument("minutes", type=float)
    for k, v in dict(start=None, kind="dots", width=16, games=128, alive=0.0, kill=1.0, hit=.15, hurt=10.0, lr=None, ent=.01, seed=0, eye=0, firm=1.0, gamma=.99).items(): p.add_argument("--" + k, default=v, type=type(v) if v is not None else (float if k == "lr" else str))
    o = p.parse_args(); torch.manual_seed(o.seed); np.random.seed(o.seed); N = o.games
    net = load(o.start) if o.start else Eyes(o.width, o.kind).to(dev); print(o.how, net.kind, "width", net.width, flush=True)
    m = Many(N, 400001 + o.seed * 10 ** 6, grey=net.kind == "grey", teach=o.how == "copy", alive=o.alive, kill=o.kill, hit=o.hit, hurt=o.hurt)
    (copy if o.how == "copy" else practise)(net, m, o); save_final(net, m, o)


best = [-1.0]
def score(net, m, o, t0, text):
    a = check(net, m); b = check(net, m, greedy=False) if o.how != "copy" else (-1, 0); m.reseed(int(np.random.randint(500000, 2 * 10 ** 9 - 10 ** 7))); s, k = max(a, b)
    if s > best[0]: best[0] = s; save(net, o.out, seconds=s, kills=k, greedy=a >= b)
    print(f"{time.time() - t0:5.0f} s  {text}  check: favourites {a[0]:.1f} s, {a[1]:.2f} kills; weighted dice {b[0]:.1f} s, {b[1]:.2f} kills   best {best[0]:.1f}", flush=True)
def save_final(net, m, o): save(net, o.out.replace(".pt", "-last.pt"))


def copy(net, m, o):
    """Eyes plays, the Insider says what it would have pressed, Eyes learns that."""
    N, T, KEEP = m.n, 32, 24                                                 # the last 24 chunks stay in a pool to learn from again
    opt = torch.optim.AdamW(net.parameters(), o.lr or 1.5e-3, weight_decay=1e-4); pool = []; mem = Memory(N); t0 = time.time(); g = 0; last = t0; seen = 0
    pa = np.zeros((N, 13), np.float32); fresh = np.ones(N, np.float32)
    while time.time() - t0 < o.minutes * 60:
        frac = (time.time() - t0) / (o.minutes * 60); lead = max(0, 1 - 4 * frac)            # the Insider holds the controls at first
        for q in opt.param_groups: q["lr"] = (o.lr or 1.5e-3) * max(.05, 1 - frac)
        net.eval(); X, P, L, S = [], [], [], []; hold = np.random.rand(N) < lead
        for t in range(T):
            x = picture(m, net.kind); X.append(x); P.append(pa); S.append(fresh); L.append(m.teach.copy())
            with torch.no_grad():
                mem.look(net.look(tensor(x, net.kind))); a = sample(net.decide(mem.flat())).cpu().numpy().astype(np.int8) - OFFS
            a = np.where(hold[:, None], m.teach, a); m.step(a); mem.press(a, m.done); pa = one_hot(a); pa[m.done > 0] = 0; fresh = m.done.astype(np.float32); seen += N
        pool.append([np.stack(q) for q in (X, P, L, S)]); pool = pool[-KEEP:]; net.train(); tot = []
        for _ in range(3):
            c = pool[np.random.randint(len(pool))] if _ else pool[-1]; who = np.random.permutation(N)[:64]
            l = lesson(net, c, who); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); tot.append(l.item())
        g += 1
        if time.time() - last > 25: score(net, m, o, t0, f"{seen / 1e6:.2f}M looks  loss {np.mean(tot):.3f}"); last = time.time(); mem = Memory(N); pa[:] = 0; pa = pa.copy(); fresh = np.ones(N, np.float32)
    score(net, m, o, t0, f"{seen / 1e6:.2f}M looks  end")


def run(net, c, who):
    X, P, L, S = (q[:, who if isinstance(q, np.ndarray) else torch.from_numpy(who).to(dev)] for q in c); T, n = X.shape[:2]
    if torch.is_tensor(X): f = torch.tanh(net.small(X))                      # the eye is frozen: X is already what it saw
    else: f = net.look(tensor(X.reshape(T * n, *X.shape[2:]), net.kind)).view(T, n, SMALL)
    # a look's own window holds the presses made after earlier looks; the newest look has none yet
    x = torch.zeros(T, n, LOOKS, SMALL + 13, device=dev); pr = torch.from_numpy(P).to(dev); fr = torch.from_numpy(S).to(dev); alive = torch.ones(T, n, device=dev); parts = []
    pad = lambda q, k: q if k == 0 else torch.cat([torch.zeros_like(q[:k]), q[:-k]])
    keep = torch.ones(T, n, 1, device=dev)
    for k in range(LOOKS):                                                   # k looks ago
        if k: keep = keep * (1 - pad(fr, k - 1))[..., None]                  # nothing from before the round began
        parts.append(torch.cat([pad(f, k), pad(pr, k)], -1) * keep)
    return torch.stack(parts[::-1], 2)                                       # T x n x 8 x (SMALL + 13): f_t beside the press that came before it


def peek(m):
    """What only the score-keeper sees while training: where everything is, and how healthy Eyes is."""
    t, n = m.things(); on = (np.arange(5) < n[:, None])[..., None]; a = np.radians(t[..., 3:4])
    q = np.concatenate([on, 1 - t[..., 2:3] / 768, np.sin(a), np.cos(a), t[..., 4:6], (t[..., :1] - 3008) / 320, (t[..., 1:2] + 4340) / 200], -1) * on
    f = m.facts.astype(np.float32); h = f[:, 2] * np.pi / 32768
    return np.c_[q.reshape(m.n, 40), (f[:, 0] - 3008) / 320, (f[:, 1] + 4340) / 200, np.sin(h), np.cos(h), f[:, 3] / 100, f[:, 6], f[:, 4] > 0, f[:, 7] / 5, np.zeros((m.n, 2))].astype(np.float32)


def practise(net, m, o):
    """PPO. By default the eye stays as it is and only the deciding part learns, which is much faster; --eye 1 trains both. The net's batch statistics stay as they were after copying, so what plays is exactly what learns."""
    N, T, GAMMA, LAM, SCALE = m.n, 64, o.gamma, .95, .2
    with torch.no_grad(): net.press.weight *= o.firm; net.press.bias *= o.firm             # above 1: surer of its favourites from the start
    base = o.lr or 3e-4; slow = [*net.eye.parameters()]; ids = {id(q) for q in [*slow, *net.critic.parameters()]}
    opt = torch.optim.Adam([dict(params=slow, k=.5 if o.eye else 0.), dict(params=[q for q in net.parameters() if id(q) not in ids], k=1.), dict(params=net.critic.parameters(), k=3.)], base, eps=1e-5)
    net.eval(); t0 = time.time(); mem = Memory(N); score(net, m, o, t0, "start"); mem = Memory(N); last = time.time(); seen = 0; g = 0; ends = []
    pa = np.zeros((N, 13), np.float32); fresh = np.ones(N, np.float32); tail = None
    while time.time() - t0 < o.minutes * 60:
        frac = (time.time() - t0) / (o.minutes * 60); warm = seen < 900000                 # the score-keeper learns first, alone
        for q in opt.param_groups: q["lr"] = 1e-3 if q["k"] == 3. else 0 if warm else base * q["k"] * max(.1, 1 - frac)
        C = dict(X=[], P=[], S=[], A=[], LP=[], V=[], R=[], D=[], Z=[])
        for t in range(T + 1):
            x = picture(m, net.kind); z = peek(m)
            with torch.no_grad():
                x = x if o.eye else net.eye(tensor(x, net.kind)); f = net.look(tensor(x, net.kind)) if o.eye else torch.tanh(net.small(x))
                if t < T: mem.look(f); flat = mem.flat()
                else: flat = torch.cat([torch.cat([mem.f[:, 1:], f[:, None]], 1), mem.a], -1).flatten(1)
                v = net.critic(torch.cat([flat, torch.from_numpy(z).to(dev)], -1))[:, 0]
            if t == T: C["V"].append(v); break
            with torch.no_grad(): out = net.decide(flat); a = sample(out); lp, _ = logp(out, a)
            an = a.cpu().numpy().astype(np.int8) - OFFS; m.step(an)
            for k, q in zip("X P S A LP V Z".split(), (x, pa, fresh, an, lp, v, z)): C[k].append(q)
            C["R"].append(m.reward * SCALE); C["D"].append(m.done.astype(np.float32)); mem.press(an, m.done); ends += [tuple(q) for q in m.final[m.done > 0]]
            pa = one_hot(an); pa[m.done > 0] = 0; fresh = m.done.astype(np.float32)
        V = torch.stack(C["V"]); R = torch.from_numpy(np.stack(C["R"])).to(dev); D = torch.from_numpy(np.stack(C["D"])).to(dev); adv = torch.zeros(T, N, device=dev); q = 0
        for t in range(T - 1, -1, -1): q = R[t] + GAMMA * V[t + 1] * (1 - D[t]) - V[t] + GAMMA * LAM * (1 - D[t]) * q; adv[t] = q
        ret = adv + V[:-1]; ev = (1 - (ret - V[:-1]).var() / ret.var()).item(); pay = R.mean().item() / SCALE * 8.75; seen += N * T; now = [np.stack(C[k]) if k != "X" or o.eye else torch.stack(C[k]) for k in ("X", "P", "A", "S")]
        # the first windows of a chunk reach back into the one before it
        join = lambda a, b: torch.cat([a, b]) if torch.is_tensor(b) else np.concatenate([a, b])
        chunk = [join(a[-(LOOKS - 1):], b) for a, b in zip(tail, now)] if tail else [join(b[:LOOKS - 1] * 0, b) for b in now]
        if not tail: chunk[3][LOOKS - 1] = 1
        tail = now; LP = torch.stack(C["LP"]); Z = torch.from_numpy(np.stack(C["Z"])).to(dev); A = torch.from_numpy(np.stack(C["A"]).astype(np.int64) + OFFS).to(dev); info = []
        for _ in range(3 if o.eye else 4):
            order = np.random.permutation(N)
            for who in np.split(order, 4):
                w = torch.from_numpy(who).to(dev); mm = run(net, chunk, who)[LOOKS - 1:].flatten(2); lp, ent = logp(net.decide(mm), A[:, w]); v = net.critic(torch.cat([mm.detach(), Z[:, w]], -1))[..., 0]
                ad = adv[:, w]; ad = (ad - ad.mean()) / (ad.std() + 1e-6); r = (lp - LP[:, w]).exp()
                pl = -torch.min(ad * r, ad * r.clamp(.85, 1.15)).mean(); vl = F.smooth_l1_loss(v, ret[:, w])
                l = pl * (0 if warm else 1) + .5 * vl - (0 if warm else o.ent) * ent.mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
                info.append((vl.item(), ent.mean().item(), (LP[:, w] - lp).mean().item()))
            if abs(np.mean([q[2] for q in info[-4:]])) > .03: break
        g += 1
        if time.time() - last > 170:
            e = np.array(ends[-200:]) if ends else np.zeros((1, 4)); i = np.mean(info, 0)
            score(net, m, o, t0, f"{seen / 1e6:.2f}M looks  playing {e[:, 0].mean() / 35:.1f} s, {e[:, 1].mean():.2f} kills  pay {pay:+.3f} a second  score-keeper explains {ev:.0%}  spread {i[1]:.2f} change {i[2]:.3f}")
            last = time.time(); mem = Memory(N); pa = np.zeros((N, 13), np.float32); fresh = np.ones(N, np.float32); tail = None
    score(net, m, o, t0, f"{seen / 1e6:.2f}M looks  end")


def lesson(net, c, who):
    w = run(net, c, who)[LOOKS - 1:]; out = net.decide(w.flatten(2)); y = torch.from_numpy(c[2][LOOKS - 1:, who].astype(np.int64) + OFFS).to(dev)
    return sum(F.cross_entropy(l.flatten(0, 1), y[..., k].flatten()) for k, l in enumerate(split(out)))


if __name__ == "__main__": main()
