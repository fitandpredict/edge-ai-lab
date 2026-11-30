"""Play episode 33's stock test frames into Chip (pd_bench inject mode) and log Google's person score per frame.

  python tools/feed_pd.py [--set test60.txt|all] [--run NAME] [--psram]

Same 60 frames, same labels as episode 33's ladder (33-chip-spots-people/code/stock/), so Google's 2019 classifier
and our espdet_pico are scored on identical pictures. Chip decodes each 640x480 JPEG, takes the centre square,
averages it to 96x96 greyscale and runs the model. Output: results/<run>.jsonl.
"""
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import serial

ROOT = Path(__file__).resolve().parent.parent
STOCK = Path(os.environ.get("STOCK", ROOT.parent / "33-chip-spots-people" / "stock"))  # episode 33's test frames


def wait_for(ser, token, timeout):
    buf, end = b"", time.time() + timeout
    while time.time() < end:
        buf += ser.read(4096)
        if token in buf:
            return buf
    raise TimeoutError(f"no {token!r} from Chip in {timeout}s; got {buf[-300:]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/cu.usbmodem1101")
    ap.add_argument("--set", default="test60.txt")
    ap.add_argument("--run")
    ap.add_argument("--psram", action="store_true", help="tensor arena in PSRAM instead of internal SRAM")
    a = ap.parse_args()
    if a.set == "all":
        frames = sorted(str(p.relative_to(STOCK)) for p in (STOCK / "frames").glob("*/*.jpg"))
    else:
        lst = Path(a.set) if Path(a.set).is_file() else STOCK / a.set
        frames = lst.read_text().split()
    ser = serial.Serial(a.port, 115200, timeout=0.2)
    ser.dtr, ser.rts = False, True
    time.sleep(0.1)
    ser.rts = False
    boot = wait_for(ser, b"CAMERA ", 15)
    nn = boot.split(b"BOOT pd_bench nn=")[1][:1].decode() if b"BOOT pd_bench" in boot else "?"
    ser.write(b"p")  # preview off: bytes on the wire aren't part of the test
    if a.psram:
        ser.write(b"a")
        wait_for(ser, b"ARENA now=psram", 10)
    ser.write(b"i")
    wait_for(ser, b"INJECT on", 10)
    run = a.run or f"google_pd_nn{nn}_{'psram' if a.psram else 'internal'}_{Path(a.set).stem}"
    (ROOT / "results").mkdir(exist_ok=True)
    out = open(ROOT / "results" / f"{run}.jsonl", "w")
    print(f"nn={nn}, {len(frames)} frames -> {out.name}", flush=True)
    for i, rel in enumerate(frames):
        jpg = (STOCK / rel).read_bytes()
        ser.write(b"J" + struct.pack("<I", len(jpg)) + jpg)
        buf = b""
        while b"PD frame" not in buf or not buf.split(b"PD frame", 1)[1].count(b"\n"):
            buf += ser.read(4096)
            if b"INJECT error" in buf:
                sys.exit(f"Chip rejected {rel}: {buf[-200:]!r}")
        line = b"PD frame" + buf.split(b"PD frame", 1)[1].split(b"\n")[0]
        kv = dict(p.split("=", 1) for p in line.decode().split()[1:])
        rec = {"frame": rel, **{k: kv[k] for k in ("arena", "nn", "view")},
               **{k: float(kv[k]) for k in ("capture_ms", "prep_ms", "invoke_ms", "person", "no_person",
                                            "conv_ms", "dc_ms", "pool_ms", "fc_ms")}}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(f"[{i + 1}/{len(frames)}] {rel}: {rec['invoke_ms']:.1f} ms, person {rec['person']:.2f}", flush=True)


if __name__ == "__main__":
    main()
