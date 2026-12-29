"""Draws one round twice from the same game: in Doom's own colours, and as the OLED's dots.

python mac/render_round.py PLAYER SEED out_prefix [SECONDS] [ROOM]     -> out_prefix_colour.mp4, out_prefix_dots.mp4, out_prefix.png
"""
import struct, subprocess, sys
import numpy as np
from PIL import Image
from doom import Doom, HERE

who, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
limit = float(sys.argv[4]) if len(sys.argv) > 4 else 999
d = open(HERE + "/../wad/doom1.wad", "rb").read()
n, at = struct.unpack("<ii", d[4:12])
where = {d[at + 16 * i + 8:at + 16 * i + 16].rstrip(b"\0"): struct.unpack("<i", d[at + 16 * i:at + 16 * i + 4])[0] for i in range(n)}
palette = np.frombuffer(d[where[b"PLAYPAL"]:where[b"PLAYPAL"] + 768], np.uint8).reshape(256, 3)


def film(path, w, h, fmt, scale):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{w}x{h}", "-r", "35", "-i", "-", "-vf", scale,
                             "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


g = Doom()
if len(sys.argv) > 5: import ctypes; ctypes.c_int.in_dll(g.lib, "arena_room").value = int(sys.argv[5])
g.start(seed, who)
colour = film(out + "_colour.mp4", 320, 168, "rgb24", "scale=1920:1008:flags=neighbor,pad=1920:1080:0:36:black")
dots = film(out + "_dots.mp4", 128, 64, "gray", "scale=1920:960:flags=neighbor,pad=1920:1080:0:60:black")
stills, after = [], 0
while g.score.tics < limit * 35 and after < 70:
    if g.score.over: after += 1; g.after()
    else: g.step(tics=1)
    b = g.dots() * 255
    c = palette[g.colours()[1:169]]
    colour.stdin.write(c.tobytes()); dots.stdin.write(b.astype(np.uint8).tobytes())
    stills.append((c, b))
for f in (colour, dots): f.stdin.close(); f.wait()
page = Image.new("RGB", (4 * 400 + 16, 2 * 218 + 16), (70, 70, 70))
for k in range(4):
    c, b = stills[(k + 1) * (len(stills) - 1) // 4]
    page.paste(Image.fromarray(c).resize((384, 202), 0), (16 + k * 400, 16)); page.paste(Image.fromarray(b.astype(np.uint8)).resize((384, 192), 0), (16 + k * 400, 234))
page.save(out + ".png")
print("seed", seed, "tics", g.score.tics, "frames", len(stills), f"trace {g.score.trace:08x}")
