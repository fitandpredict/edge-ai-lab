"""Play tag with both brains on the ESP32-S3. The Mac runs the physics and waits for the chip's moves.

  python tools/chip_match.py results/runs/fair [--port /dev/cu.usbmodem101] [--games 5] [--fake]
First checks 200 real positions against the Mac's brains, then plays whole games on both and compares the endings.
--fake uses the Mac's brains in place of the chip, to test this script. Needs pyserial. Writes results/chip_match.json.
"""
import sys, json, glob, struct, argparse
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("run"); a.add_argument("--port"); a.add_argument("--games", type=int, default=5); a.add_argument("--fake", action="store_true")
A = a.parse_args(); sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = ["x", "x", A.run]
import matches as M, tag_env as E, jax, jax.numpy as jnp, numpy as np
b, _, pil = M.load(Path(A.run)/"final.npz"); P = jnp.array(pil)
mac = jax.jit(lambda o: jnp.stack([M.net(b[0][0], b[0][1], o[0]), M.net(b[1][0], b[1][1], o[1])]))
see, step, reset = jax.jit(E.observe), jax.jit(E.step), jax.jit(E.reset); us = []
if not A.fake:
    import serial
    port = A.port or next(iter(glob.glob("/dev/cu.usbmodem*")), None) or sys.exit("Chip not found: plug the ESP32-S3 in over USB")
    ser = serial.Serial(port, 921600, timeout=1); ser.reset_input_buffer(); ser.write(b"I"); info = json.loads(ser.readline()); print(info)
else: info = {"fake": True}


def chip(o):
    if A.fake: return np.asarray(mac(o))
    ser.write(b"\xaa\x55" + np.asarray(o, "<f4").tobytes()); r = ser.read(42)
    assert len(r) == 42 and r[:2] == b"\x55\xaa", "bad answer from the chip"
    us.append(struct.unpack("<2I", r[34:])); return np.frombuffer(r[2:34], "<f4").reshape(2, 4)


def game(brain, seed):
    g = reset(jax.random.PRNGKey(seed), P); seen = []; ev = 0
    while ev == 0: o = see(g); seen.append(np.asarray(o)); g, _, _, _, e = step(g, jnp.asarray(brain(o)), P); ev = int(e)
    return ev, float(g.t)*E.DT, seen


name = ["", "tag", "chaser crashed", "runner crashed", "runner survived"]; rows = []
seen = game(mac, 100)[2]; pick = [seen[i] for i in np.linspace(0, len(seen)-1, 200).astype(int)]
err = max(float(np.abs(chip(o) - np.asarray(mac(o))).max()) for o in pick); print(f"largest difference in any motor command: {err:.1e}")
for s in range(A.games):
    m, c = game(mac, s), game(chip, s); rows.append(dict(seed=s, mac=[name[m[0]], round(m[1], 2)], chip=[name[c[0]], round(c[1], 2)])); print(rows[-1], flush=True)
out = dict(run=A.run, info=info, max_err=err, games=rows)
if us: u = np.array(us); out["us_median"] = np.median(u, 0).tolist(); out["us_both_median"] = float(np.median(u.sum(1))); out["share_of_10ms_pct"] = out["us_both_median"]/100; print({k: out[k] for k in ("us_median", "us_both_median", "share_of_10ms_pct")})
if not A.fake: (Path(__file__).resolve().parent.parent/"results/chip_match.json").write_text(json.dumps(out, indent=1))
