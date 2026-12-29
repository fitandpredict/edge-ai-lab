"""Where does a trained Insider spend its time, and what does it press? python mac/watch_net.py NET.npz [FIRST LAST]"""
import collections, ctypes as C, sys
import numpy as np
from doom import Doom, Score
g = Doom(); w = np.load(sys.argv[1])["w"].astype(np.float32)
C.c_void_p.in_dll(g.lib, "insider_weights").value = w.ctypes.data


class Action(C.Structure): _fields_ = [(k, C.c_int8) for k in ("turn", "forward", "side", "fire")]


act = Action.in_dll(g.lib, "arena_action"); a, b = (int(x) for x in (sys.argv[2:4] or (3001, 3100)))
spots, press, T, K, H, S = collections.Counter(), collections.Counter(), [], 0, 0, 0
for s in range(a, b + 1):
    g.start(s, "insider")
    while not g.step(tics=12):
        f = g.facts(); spots[(round(f.x / 64) * 64, round(f.y / 64) * 64)] += 1
        press["turn %+d" % act.turn] += 1; press["forward %+d" % act.forward] += 1; press["side %+d" % act.side] += 1; press["fire %d" % act.fire] += 1
    T.append(g.score.tics / 35); K += g.score.kills; H += g.score.hits; S += g.score.shots
n = sum(spots.values()); T = np.array(T)
print(f"alive mean {T.mean():.1f} s, median {np.median(T):.1f}, {T.min():.1f} to {T.max():.1f}, full two minutes {(T >= 119.9).sum()} of {len(T)}; kills {K / len(T):.2f}, hits {H} of {S} shots")
print("spots:", [(k, f"{100 * v / n:.0f}%") for k, v in spots.most_common(8)]); print("buttons:", {k: f"{100 * v / n:.0f}%" for k, v in sorted(press.items())})
