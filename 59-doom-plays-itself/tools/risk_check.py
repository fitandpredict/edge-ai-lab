"""Runs the same stretch of Doom's built-in demo with each stand-in net on core 1, one restart per run.

python tools/risk_check.py PORT out.txt [modes, default 0 1 3 4 5 0]     (needs pyserial)
python tools/risk_check.py table out.txt
"""
import re, sys, time
from statistics import mean

FIRST, LAST = 5, 40          # blocks of 35 tics; the demo starts in block 4
LINE = re.compile(r"BLOCK (\d+) mode (\d) ms (\d+) frames (\d+) work (\d+) max (\d+) runs (\d+) each (\d+)( mixed)?")


def measure(port, path, modes):
    import serial

    def connect():
        for _ in range(50):
            try:
                return serial.Serial(port, 115200, timeout=0.3)
            except Exception:
                time.sleep(0.2)
        raise SystemExit("board not found")
    with open(path, "w") as f:
        for m in modes:
            s = connect(); s.write(b"r"); s.flush(); time.sleep(0.7); s.close(); s = connect()
            f.write(f"RUN {m}\n")
            end, sent, last = time.time() + 65, False, -1
            while time.time() < end and last < LAST:
                w = s.readline().decode(errors="replace")
                f.write(w)
                if not sent and "playing: DOOM" in w: s.write(str(m).encode()); sent = True
                k = LINE.search(w)
                if k: last = int(k[1])
            s.close()
            print("mode", m, "reached block", last, flush=True)


def table(path):
    runs = []
    for w in open(path):
        if w.startswith("RUN"): runs.append((int(w.split()[1]), {}))
        k = LINE.search(w)
        if k and runs and not k[9] and FIRST <= int(k[1]) < LAST and int(k[2]) == runs[-1][0]: runs[-1][1][int(k[1])] = [int(k[i]) for i in range(3, 9)]
    base = runs[0][1]
    print("mode blocks tics/s pics/s  game ms (same scenes, no net)  change  worst ms  net ms  nets/s")
    for m, b in runs:
        same = sorted(set(b) & set(base)); ms = sum(b[i][0] for i in same)
        work, ref = mean(b[i][2] for i in same) / 1000, mean(base[i][2] for i in same) / 1000
        n = sum(b[i][4] for i in same)
        print(f"{m:4} {len(same):6} {len(same) * 35000 / ms:6.1f} {sum(b[i][1] for i in same) * 1000 / ms:6.1f} {work:8.2f} ({ref:.2f}) {100 * (work / ref - 1):+20.1f}% {max(b[i][3] for i in same) / 1000:8.1f}"
              f" {sum(b[i][4] * b[i][5] for i in same) / n / 1000 if n else 0:8.1f} {n * 1000 / ms:7.1f}")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "table": table(a[2])
    else: measure(a[1], a[2], [int(x) for x in a[3:]] or [0, 1, 3, 4, 5, 0])
