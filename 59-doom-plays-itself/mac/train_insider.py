"""Trains the Insider by trial and error: wiggle all its weights, keep the directions that live longer (evolution strategies).
python mac/train_insider.py MINUTES OUT.npz [BONUS_PER_KILL] [RANDOM_SEED] [START.npz]
Practice rounds only: seeds from 100000 up. Progress is checked on 3001 to 3200. Rounds 1 to 100 are never touched here."""
import ctypes as C, sys, time
from multiprocessing import Pool
import numpy as np
IN, HID, OUT = 44, 32, 13
N = IN * HID + OUT * (HID + 1)
lib = None


def open_game():
    global lib
    from doom import Doom
    lib = Doom().lib; lib.game_try.restype = C.c_float
    lib.game_try.argtypes = [np.ctypeslib.ndpointer(np.float32), C.c_int, C.c_int, C.c_float]


def play(job):
    w, seed, rounds, bonus = job
    return lib.game_try(w.astype(np.float32), seed, rounds, bonus)


if __name__ == "__main__":
    minutes, out = float(sys.argv[1]), sys.argv[2]
    bonus = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    PAIRS, ROUNDS, SIGMA, RATE = 96, 8, 0.1, 0.04
    start = np.load(sys.argv[5])["w"] if len(sys.argv) > 5 else None
    w = start.astype(float) if start is not None else np.concatenate([rng.normal(0, 1 / IN ** .5, IN * HID), rng.normal(0, .3 / HID ** .5, OUT * (HID + 1))])
    m = np.zeros(N); v = np.zeros(N); best = (-1, w); t0 = time.time(); g = 0; log = []
    with Pool(8, initializer=open_game) as pool:
        while time.time() - t0 < minutes * 60:
            g += 1; e = rng.normal(size=(PAIRS, N)); seed = 100000 + g * ROUNDS
            s = np.array(pool.map(play, [(w + SIGMA * k * d, seed, ROUNDS, bonus) for d in e for k in (1, -1)], chunksize=4))
            rank = np.empty(len(s)); rank[s.argsort()] = np.linspace(-.5, .5, len(s))
            grad = (rank[0::2] - rank[1::2]) @ e / (PAIRS * SIGMA) - 0.002 * w
            m = .9 * m + .1 * grad; v = .99 * v + .01 * grad ** 2
            w = w + RATE * (m / (1 - .9 ** g)) / (np.sqrt(v / (1 - .99 ** g)) + 1e-8)
            if g % 10 == 0:
                c = np.mean(pool.map(play, [(w, 3001 + 25 * i, 25, 0) for i in range(8)], chunksize=1)); reward = np.mean(pool.map(play, [(w, 3001 + 25 * i, 25, bonus) for i in range(8)], chunksize=1)); log.append((time.time() - t0, g, c))
                if c > best[0]: best = (c, w.copy()); np.savez(out, w=best[1].astype(np.float32), score=c, log=np.array(log))
                if g % 40 == 0: print(f"{time.time() - t0:5.0f} s  gen {g}  practice {s.mean():.1f}  check {c:.1f} s alive, {(reward - c) / max(bonus, 1e-9):.1f} kills and hits  best {best[0]:.1f}", flush=True)
    np.savez(out, w=best[1].astype(np.float32), score=best[0], log=np.array(log)); print("best", best[0])
