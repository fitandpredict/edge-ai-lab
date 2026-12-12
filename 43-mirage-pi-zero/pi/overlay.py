"""Draw Mirage's boxes, masks, labels and read text over each photo, plus one contact sheet.

usage: python overlay.py RESULTS.jsonl PHOTO_ROOT OUT_DIR
PHOTO_ROOT replaces the Pi-side 'photos/' prefix of each row's img path.
"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont

COLS = [(255, 209, 102), (6, 214, 160), (17, 138, 178), (239, 71, 111), (155, 93, 229), (255, 140, 66)]
rows_path, root, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 14)
except OSError:
    font = small = ImageFont.load_default()

tiles, seen = [], set()
for line in open(rows_path):
    d = json.loads(line)
    img_rel = d["img"].split("photos/", 1)[-1]
    if img_rel in seen:
        continue
    seen.add(img_rel)
    im = Image.open(os.path.join(root, img_rel)).convert("RGB")
    W, H = im.size
    sx, sy = W / 1000, H / 1000
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    r = d["result"]
    objs = sorted(r.get("objects", []), key=lambda o: -o.get("score", 0))
    for i, o in enumerate(objs):
        c = COLS[i % len(COLS)]
        for poly in o.get("mask") or []:
            pts = [(poly[k] * sx, poly[k + 1] * sy) for k in range(0, len(poly) - 1, 2)]
            if len(pts) >= 3:
                od.polygon(pts, fill=c + (70,), outline=c + (220,))
    im = Image.alpha_composite(im.convert("RGBA"), over)
    dr = ImageDraw.Draw(im)
    for i, o in enumerate(objs):
        c = COLS[i % len(COLS)]
        x0, y0, x1, y1 = o["bbox"]
        box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
        dr.rectangle(box, outline=c, width=3)
        lab = f"{o['name']} {o.get('score', 0):.2f}"
        tw = dr.textlength(lab, font=font)
        ty = max(0, box[1] - 22)
        dr.rectangle((box[0], ty, box[0] + tw + 8, ty + 22), fill=c)
        dr.text((box[0] + 4, ty + 2), lab, fill=(20, 20, 20), font=font)
    for t in r.get("text", []):
        x0, y0, x1, y1 = t["bbox"]
        b = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
        dr.rectangle(b, outline=(255, 255, 255), width=2)
        dr.text((b[0], b[3] + 1), t.get("string", ""), fill=(255, 255, 255), font=small,
                stroke_width=2, stroke_fill=(0, 0, 0))
    cap = f"{os.path.basename(img_rel)}  {d['ms'] / 1000:.1f} s on the Pi"
    dr.rectangle((0, H - 26, dr.textlength(cap, font=font) + 12, H), fill=(0, 0, 0))
    dr.text((6, H - 24), cap, fill=(255, 255, 255), font=font)
    im = im.convert("RGB")
    name = img_rel.replace("/", "_")
    im.save(os.path.join(out, name), quality=92)
    tiles.append(im)

tw, th = 400, 300
cols = 6
sheet = Image.new("RGB", (cols * tw, ((len(tiles) + cols - 1) // cols) * th), (30, 30, 30))
for i, t in enumerate(tiles):
    t = t.copy()
    t.thumbnail((tw, th))
    sheet.paste(t, ((i % cols) * tw, (i // cols) * th))
sheet.save(os.path.join(out, "_sheet.jpg"), quality=88)
print(len(tiles), "overlays ->", out)
