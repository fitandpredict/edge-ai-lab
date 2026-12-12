"""Run Cactus Mirage on images and log time, peak RAM and the full JSON per image.

usage: python run_mirage.py OUT.jsonl IMG [IMG ...]
Works the same on the Mac and the Pi Zero 2 W (ep 43).
"""
import json, os, platform, resource, sys, time

os.environ.setdefault("CACTUS_TELEMETRY", "0")


def peak_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e6 if platform.system() == "Darwin" else r / 1e3  # bytes on macOS, KB on Linux


def temp_c():
    try:
        return int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000
    except OSError:
        return None


out, imgs = sys.argv[1], sys.argv[2:]
t0 = time.perf_counter()
import cactus  # noqa: E402

t_import = time.perf_counter() - t0
t0 = time.perf_counter()
vision = cactus.Mirage()
t_load = time.perf_counter() - t0
print(f"import {t_import:.2f}s  load {t_load:.2f}s  peak {peak_mb():.1f} MB", flush=True)

with open(out, "a") as f:
    for i, img in enumerate(imgs):
        t0 = time.perf_counter()
        res = vision.describe(img, fields=["bbox", "score", "mask"],
                              mask_format="polygons")
        ms = (time.perf_counter() - t0) * 1000
        row = dict(img=img, ms=round(ms, 1), first=(i == 0), load_s=round(t_load, 2),
                   peak_mb=round(peak_mb(), 1), temp_c=temp_c(), host=platform.node(),
                   machine=platform.machine(), result=res)
        f.write(json.dumps(row, default=str) + "\n")
        f.flush()
        desc = res.get("reasoning") if isinstance(res, dict) else None
        print(f"{os.path.basename(img)}: {ms:.0f} ms  peak {row['peak_mb']} MB  temp {row['temp_c']}  {str(desc)[:100]}",
              flush=True)
