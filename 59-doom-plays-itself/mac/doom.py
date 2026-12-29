"""Doom's test room from Python. One game per process (the engine keeps its state in globals)."""
import ctypes as C
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Score(C.Structure):
    _fields_ = [(k, C.c_int) for k in "seed tics health kills shots hits alive over".split()] + [("trace", C.c_uint)]


class Thing(C.Structure):
    _fields_ = [(k, C.c_int) for k in "x y dist angle visible fireball".split()]


class Facts(C.Structure):
    _fields_ = [(k, C.c_int) for k in "x y angle health hurt hurt_angle blocked n".split()] + [("see", Thing * 5)]


class Doom:
    def __init__(self, quiet=True):
        self.lib = L = C.CDLL(os.path.join(HERE, "build", "libdoom.dylib"))
        L.game_score.restype = C.POINTER(Score)
        L.game_draw.restype = L.game_colours.restype = C.POINTER(C.c_uint8)
        keep = os.dup(1)
        if quiet:
            n = os.open(os.devnull, os.O_WRONLY); os.dup2(n, 1); os.close(n)
        L.game_open(os.path.join(HERE, "../wad/doom1.wad").encode(), os.path.join(HERE, "../wad/prboom-plus.wad").encode())
        L.fflush(None); os.dup2(keep, 1); os.close(keep)

    WHO = {None: 0, "dice": 1, "worm": 2, "fly": 3, "insider": 4, "eyes": 5}
    def start(self, seed, who=None): self.lib.game_start(seed, self.WHO[who]); return self.score
    def step(self, turn=0, forward=0, side=0, fire=0, tics=4): return self.lib.game_step(turn, forward, side, fire, tics)
    def after(self): self.lib.game_after()

    @property
    def score(self): return self.lib.game_score().contents

    def facts(self): f = Facts(); self.lib.game_facts(C.byref(f)); return f

    def dots(self):
        p = np.ctypeslib.as_array(self.lib.game_draw(), (8, 1, 128))
        return ((p >> np.arange(8, dtype=np.uint8).reshape(1, 8, 1)) & 1).reshape(64, 128)

    def colours(self): return np.ctypeslib.as_array(self.lib.game_colours(), (170, 320)).copy()
