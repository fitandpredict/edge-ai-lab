"""Records the exact dots the board sends to the OLED, over USB, and turns them into pictures.

python tools/record.py capture PORT out.txt SECONDS     (needs pyserial)
python tools/record.py render out.txt out.mp4           (needs numpy and ffmpeg)
python tools/record.py sheet out.txt out.png [COUNT]    (needs numpy and Pillow)

The line format comes from Viteckpl/Doomek: "#F tic ms note_no notes picture checksum".
"""
import base64, subprocess, sys, time


def capture(port, path, seconds):
    import serial
    s = serial.Serial(port, 115200, timeout=0.2)
    s.write(b"f")
    end = time.time() + seconds
    with open(path, "wb") as f:
        while time.time() < end:
            f.write(s.read(65536))
        s.write(b"f")
    s.close()


def frames(path):
    good, bad = [], 0
    for line in open(path, "rb"):
        line = line.strip()
        i = line.find(b"#F ")
        if i < 0:
            continue
        part = line[i:].split(b" ")
        total = 0
        for b in line[i:-9]:
            total = (total * 31 + b) & 0xFFFFFFFF
        if len(part) != 7 or part[6] != b"%08x" % total:
            bad += 1
            continue
        good.append((int(part[1]), int(part[2]), base64.b64decode(part[5])))
    print(f"{len(good)} good frames, {bad} damaged")
    return good


def dots(raw):
    import numpy as np
    p = np.frombuffer(raw, np.uint8).reshape(8, 1, 128)
    return ((p >> np.arange(8).reshape(1, 8, 1)) & 1).reshape(64, 128).astype(np.uint8) * 255


def render(path, out):
    fr = frames(path)
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "128x64", "-r", "35", "-i", "-",
                           "-vf", "scale=1792:896:flags=neighbor,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black", "-c:v", "libx264", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    t0, j = fr[0][1], 0
    for i in range(int((fr[-1][1] - t0) * 35 / 1000) + 1):
        while j + 1 < len(fr) and fr[j + 1][1] - t0 <= i * 1000 / 35:
            j += 1
        ff.stdin.write(dots(fr[j][2]).tobytes())
    ff.stdin.close()
    ff.wait()


def sheet(path, out, count=12):
    from PIL import Image
    fr = frames(path)
    page = Image.new("L", (3 * 400 + 16, (count + 2) // 3 * 208 + 16), 70)
    for k in range(count):
        im = Image.fromarray(dots(fr[k * (len(fr) - 1) // max(1, count - 1)][2])).resize((384, 192), Image.NEAREST)
        page.paste(im, (16 + k % 3 * 400, 16 + k // 3 * 208))
    page.save(out)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "capture": capture(a[2], a[3], float(a[4]))
    elif a[1] == "render": render(a[2], a[3])
    else: sheet(a[2], a[3], *map(int, a[4:5]))
