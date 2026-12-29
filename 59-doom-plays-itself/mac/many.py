"""Many Dooms at once for training Eyes: python arrays in, python arrays out."""
import ctypes as C, filecmp, os, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


class Seat(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in "dots grey teach facts reward done final".split()] + [("grey_wanted", C.c_int), ("teach_wanted", C.c_int)] + \
               [(k, C.c_float) for k in "alive kill hit hurt".split()]


class Many:
    def __init__(self, n, first_seed, grey=False, teach=True, alive=1.0, kill=6.0, hit=0.9, hurt=0.0, insider=None):
        self.n = n; self.lib = C.CDLL(HERE + "/build/libvec.dylib")
        self.pages = np.zeros((n, 8, 128), np.uint8); self.grey = np.zeros((n, 64, 128), np.uint8); self.teach = np.zeros((n, 4), np.int8)
        self.facts = np.zeros((n, 38), np.int32); self.reward = np.zeros(n, np.float32); self.done = np.zeros(n, np.uint8); self.final = np.zeros((n, 4), np.int32)
        self.seat = Seat(*(a.ctypes.data for a in (self.pages, self.grey, self.teach, self.facts, self.reward, self.done, self.final)), int(grey), int(teach), alive, kill, hit, hurt)
        self.insider = None if insider is None else np.load(insider)["w"].astype(np.float32)
        d = HERE + "/build/many"; os.makedirs(d, exist_ok=True)              # kept: macOS checks every new library once, and that is slow
        for i in range(n):
            f = f"{d}/doom{i}.dylib"
            if not os.path.exists(f) or not filecmp.cmp(f, HERE + "/build/libdoom.dylib", shallow=False):
                if os.path.exists(f): os.remove(f)
                shutil.copy(HERE + "/build/libdoom.dylib", f)
        keep = os.dup(1); null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 1)
        ok = self.lib.vec_open(n, d.encode(), (HERE + "/../wad/doom1.wad").encode(), (HERE + "/../wad/prboom-plus.wad").encode(), C.byref(self.seat), first_seed,
                               None if self.insider is None else self.insider.ctypes.data_as(C.c_void_p))
        C.CDLL(None).fflush(None); os.dup2(keep, 1); os.close(keep); os.close(null)
        assert ok == n

    def step(self, act): a = np.ascontiguousarray(act, np.int8); self.lib.vec_step(a.ctypes.data_as(C.c_void_p))
    def reseed(self, first): self.lib.vec_reseed(first)

    def things(self):
        """health is facts[:, 3]; each of the five nearest: x, y, dist, angle (degrees, left is positive), visible, fireball"""
        t = self.facts[:, 8:].reshape(self.n, 5, 6).astype(np.float32); t[..., 3] *= 360 / 65536
        return t, self.facts[:, 7]


def unpack(pages):
    """n x 8 x 128 bytes -> n x 64 x 128 dots"""
    b = np.unpackbits(pages[:, :, None, :], axis=2, bitorder="little"); return b.reshape(len(pages), 64, 128)
