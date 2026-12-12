"""Pack the Pi's real Mirage results + their photos into demo_ui/ (data.js + img/) for the demo UI.

usage: python demo_ui/build_data.py   (photos in showcase/ and ../34-pi-zero-sees/photos)
Every number shown in the UI comes from these rows: ms, peak_mb, temp_c, objects, text, reasoning.
"""
import json, os, shutil
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
EP34 = os.path.join(CODE, "../34-pi-zero-sees/photos")  # the desk photos from episode 34
IMG = os.path.join(HERE, "img")
os.makedirs(IMG, exist_ok=True)


def rows(name):
    return [json.loads(l) for l in open(os.path.join(CODE, "results", name))]


def locate(img):
    rel = img.split("photos/", 1)[-1]
    for base in (os.path.join(CODE, "showcase"), EP34, os.path.join(EP34, "..")):
        for cand in (os.path.join(base, rel), os.path.join(base, rel.replace("showcase/", ""))):
            if os.path.exists(cand):
                return cand
    raise FileNotFoundError(img)


def pack(row, key, **extra):
    src = locate(row["img"])
    dst = os.path.join(IMG, key + ".jpg")
    im = Image.open(src).convert("RGB")
    im.thumbnail((1280, 1280))
    im.save(dst, quality=88)
    r = row["result"]
    objs = sorted(r.get("objects", []), key=lambda o: -o.get("score", 0))
    return dict(key=key, src="img/" + key + ".jpg", w=im.width, h=im.height, ms=row["ms"],
                peak_mb=row["peak_mb"], temp_c=row["temp_c"],
                objects=[dict(name=o["name"], score=round(o.get("score", 0), 2), bbox=o["bbox"],
                              mask=o.get("mask") or []) for o in objs[:14]],
                text=[dict(s=t.get("string", ""), bbox=t["bbox"], score=round(t.get("score", 0), 2))
                      for t in r.get("text", []) if t.get("score", 0) >= 0.45][:12],
                reasoning=r.get("reasoning", ""), scene=r.get("scene", {}), **extra)


data = {"ref": {"smolvlm_s": 111.4, "smolvlm_mb": 279.9, "ram_mb": 416, "throttle_c": 80}}

# 1. rematch: the warm run of ep 34's glasses photo
pi = rows("pi.jsonl")
data["rematch"] = [pack(pi[1], "rematch_glasses", title="EP 34's PHOTO", stamp="4.2 s vs 111 s")]

# 2. showcase photos
notes = {"stop_sign": ("READ IT: STOP", "good"), "dog_couch": ("WHERE'S THE DOG?", "bad"),
         "neon_street": ("READS: LE BON, TAILOR", "good"), "fruit_market": ("FRUIT? 'FRAMED PICTURES'", "bad"),
         "street_crosswalk": ("EVERYONE IS A 'RUNNER'", "meh"), "breakfast": ("12 BOWLS AND A MEATBALL", "good"),
         "desk": ("LAPTOP, MUG, PHONE", "good"), "kitchen": ("PLATES, GLASSES, WINE", "good"),
         "cyclists": ("BIKES? 'CROWD'", "meh")}
# the order the Pi ran them in, so the temperature gauge climbs the way it really did
order = ["breakfast", "cyclists", "desk", "dog_couch", "fruit_market", "kitchen", "neon_street", "stop_sign",
         "street_crosswalk"]
sc = {os.path.basename(r["img"])[:-4]: r for r in rows("showcase.jsonl") if "/frames/" not in r["img"]}
data["showcase"] = [pack(sc[k], k, title=k.replace("_", " ").upper(), stamp=notes[k][0], mood=notes[k][1])
                    for k in order]

# 3. video: dog clip frames (2 fps from the source), each with the Pi's real time
data["video"] = [pack(r, "dogs_%02d" % i, cow=any(o["name"] == "cow" for o in r["result"]["objects"]))
                 for i, r in enumerate(r for r in rows("showcase.jsonl") if "/frames/dogs/" in r["img"])]
data["video_src_fps"] = 2

# 4. "what it thinks vs what it is": ep 34's scored photos (truth typed by hand in ep 34)
truth = {"05": "MINION TOY", "12": "MULTIMETER", "13": "USB HUB", "11": "SMARTPHONE", "02": "STAPLER",
         "08": "TV REMOTE"}
batch = {os.path.basename(r["img"])[:-4]: r for r in rows("pi_batch.jsonl")}
# the guess = the main object its own reasoning line names (the top score is sometimes the table)
guess = {"05": "TOY SOLDIERS", "12": "GUITAR PICKS", "13": "HAIR DRYER", "11": "REMOTE CONTROL",
         "02": "CYLINDRICAL TUBE", "08": "HANDHELD CONSOLE"}
data["misses"] = [pack(batch[k], "miss_" + k, truth=v, guess=guess[k]) for k, v in truth.items()]
hits = {"09": "CALCULATOR", "06": "COMPUTER MOUSE", "04": "GLASSES"}
data["hits"] = [pack(batch[k], "hit_" + k, truth=v) for k, v in hits.items()]

with open(os.path.join(HERE, "data.js"), "w") as f:
    f.write("window.DATA = " + json.dumps(data) + ";\n")
print({k: len(v) for k, v in data.items() if isinstance(v, list)})
for m in data["misses"]:
    print(m["key"], m["guess"], "vs", m["truth"])
