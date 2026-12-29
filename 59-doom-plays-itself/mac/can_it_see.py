"""Can a small net find imps and fireballs in the OLED's dots? python mac/can_it_see.py dots|grey WIDTH [SECONDS]"""
import sys, time
import numpy as np, torch, torch.nn.functional as F
from many import Many, unpack
from eyes_net import Eye
kind, width, seconds = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 25
dev = "mps"; torch.manual_seed(0); rng = np.random.default_rng(0)


def collect(first, steps):
    m = Many(64, first, grey=True); X, Y, D = [], [], []
    for i in range(steps):
        a = m.teach.copy(); r = rng.random(64) < .35; a[r] = np.c_[rng.integers(-2, 3, 64), rng.integers(-1, 2, 64), rng.integers(-1, 2, 64), rng.integers(0, 2, 64)][r]
        m.step(a)
        if i % 8: continue
        t, n = m.things(); y = np.zeros((64, 2, 16), np.float32); d = np.full((64, 2, 16), 9999.)
        g, k = np.nonzero((np.arange(5) < n[:, None]) & (t[..., 4] > 0) & (abs(t[..., 3]) < 43)); q = t[g, k]
        col = np.clip((64 - 64 * np.tan(np.radians(q[:, 3]))) // 8, 0, 15).astype(int); f = q[:, 5].astype(int)
        y[g, f, col] = 1; np.minimum.at(d, (g, f, col), q[:, 2])
        X.append(np.packbits(unpack(m.pages), axis=2) if kind == "dots" else m.grey.copy()); Y.append(y); D.append(d)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(D)


def tensor(x):
    x = np.unpackbits(x, axis=2).astype(np.float32) if kind == "dots" else x.astype(np.float32) / 255
    return torch.from_numpy(x)[:, None].to(dev)


X, Y, D = collect(300001, 8000); print("collected", len(X), flush=True); cut = len(X) * 9 // 10
net = Eye(width).to(dev); head = torch.nn.Linear(net.features, 32).to(dev); opt = torch.optim.AdamW([*net.parameters(), *head.parameters()], 2e-3); t0 = time.time(); n = 0
while time.time() - t0 < seconds:
    for g in opt.param_groups: g["lr"] = 2e-3 * max(.05, 1 - (time.time() - t0) / seconds)
    i = rng.integers(0, cut, 256); loss = F.binary_cross_entropy_with_logits(head(net(tensor(X[i]))).view(-1, 2, 16), torch.from_numpy(Y[i]).to(dev), pos_weight=torch.tensor(4., device=dev))
    opt.zero_grad(); loss.backward(); opt.step(); n += 1
net.eval()
with torch.no_grad(): P = np.concatenate([head(net(tensor(X[i:i + 512]))).view(-1, 2, 16).cpu().numpy() for i in range(cut, len(X), 512)])
Y, D = Y[cut:], D[cut:]; line = f"{kind} w{width}: {len(X)} looks, {n} steps |"
for f, name in ((0, "imp"), (1, "fireball")):
    near = np.maximum(np.maximum(Y[:, f], np.pad(Y[:, f], ((0, 0), (1, 0)))[:, :16]), np.pad(Y[:, f], ((0, 0), (0, 1)))[:, 1:])
    thr = np.quantile(P[:, f][near == 0], .99); hit = np.maximum(np.maximum(P[:, f], np.pad(P[:, f], ((0, 0), (1, 0)), constant_values=-99)[:, :16]), np.pad(P[:, f], ((0, 0), (0, 1)), constant_values=-99)[:, 1:]) > thr
    line += f" {name} found at 1% false alarms a column:" + "".join(f" {a}-{b} units {hit[(Y[:, f] > 0) & (D[:, f] >= a) & (D[:, f] < b)].mean():.0%}" for a, b in ((0, 128), (128, 256), (256, 384), (384, 700))) + " |"
print(line)
