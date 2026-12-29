"""Plays rounds on the Mac, one process per player, and prints a table; -v also prints each round the way the board does.
python mac/rounds.py FIRST LAST [dice worm fly insider eyes worm-numb fly-numb] [-v] [room=1]   (rooms: 1 lights out, 2 new wallpaper, 3 grilles boarded up)"""
import sys
from multiprocessing import Pool
import numpy as np


def play(job):
    import ctypes
    from doom import Doom
    who, a, b, room = job; g = Doom(); out = []; ctypes.c_int.in_dll(g.lib, "arena_room").value = room
    if who.endswith("-numb"): ctypes.c_int.in_dll(g.lib, "arena_numb").value = 1
    for seed in range(a, b + 1):
        s = g.start(seed, who.split("-")[0])
        while not g.step(tics=35): pass
        out.append((s.seed, s.tics, s.kills, s.shots, s.hits, s.health, s.over, s.trace))
    return who, out


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if x != "-v" and not x.startswith("room=")]; room = int(([x[5:] for x in sys.argv if x.startswith("room=")] or [0])[0])
    a, b = int(args[0]), int(args[1]); who = args[2:] or ["dice", "worm", "fly"]
    alive = {}
    PART = 13                                      # rounds a process plays; a fresh process each time, the engine opens only once
    with Pool(8, maxtasksperchild=1) as pool:
        parts = pool.map(play, [(w, i, min(i + PART - 1, b), room) for w in who for i in range(a, b + 1, PART)], chunksize=1)
        for name in who:
            rs = [r for n, part in parts if n == name for r in part]
            if "-v" in sys.argv:
                for r in rs: print("ROUND %s seed %d room %d tics %d kills %d shots %d hits %d health %d over %d trace %08x" % (name.capitalize(), r[0], room, *r[1:]))
            t = alive[name] = np.array([r[1] / 35 for r in rs]); k = np.array([r[2] for r in rs])
            print(f"{name:9s} {len(rs)} rounds: alive mean {t.mean():5.1f} s, median {np.median(t):5.1f}, {t.min():.1f} to {t.max():.1f}, "
                  f"full two minutes {sum(r[6] == 2 for r in rs)}; kills {k.mean():.2f} a round; hits {sum(r[4] for r in rs)} of {sum(r[3] for r in rs)} shots")
    base = alive.get("dice")
    for name, t in alive.items():
        for other in ([base] if base is not None and name != "dice" else []) + ([alive[name + "-numb"]] if name + "-numb" in alive else []):
            d = t - other; e = 1.96 * d.std(ddof=1) / len(d) ** .5
            print(f"{name} minus {'dice' if other is base else name + '-numb'}, same seeds: {d.mean():+.1f} s (95% range {d.mean() - e:+.1f} to {d.mean() + e:+.1f}), better in {(d > 0).mean():.0%}")
