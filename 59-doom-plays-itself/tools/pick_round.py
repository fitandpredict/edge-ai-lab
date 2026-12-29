"""Tells the board to play one round, for filming: python tools/pick_round.py PORT PLAYER ROUND [ROOM]   (needs pyserial)
Prints the result line when the round is over. The board then carries on with the next players by itself."""
import sys, time
import serial
port, who, seed = sys.argv[1], sys.argv[2].lower(), int(sys.argv[3])
s = serial.Serial(port, 115200, timeout=1)
room = int(sys.argv[4]) if len(sys.argv) > 4 else 0
s.write(b"p%s%d%03d\n" % (b"%d" % room if room else b"", ["dice", "worm", "fly", "insider", "eyes"].index(who) + 1, seed))
print(time.strftime("%H:%M:%S"), who, "round", seed, "room", room, "starts in a second", flush=True)
end, found = time.time() + 135, False
while time.time() < end:
    line = s.readline().decode(errors="replace").strip()
    if any(k in line for k in ("Guru", "assert", "rst:")): print(line)
    if line.lower().startswith(f"round {who} seed {seed} room {room} "): print(time.strftime("%H:%M:%S"), line, flush=True); found = True
    elif found and line.startswith("BRAIN"): print(line); break
