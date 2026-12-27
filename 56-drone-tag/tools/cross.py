"""Every final runner against every final chaser, including ones from training runs it never met.
python tools/cross.py out.json fair fair_s2 fair_s3 ...   (512 games per pair; all runs must share one arena)"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); R = Path(__file__).resolve().parent.parent/"results/runs"
out, names = sys.argv[1], sys.argv[2:]; sys.argv = ["x", "x", str(R/names[0])]
import matches as M, numpy as np
B = {n: M.load(R/n/"final.npz")[0] for n in names}
ch = {**{n: M.ours(b[0]) for n, b in B.items()}, "ep27": M.ep27(), "hovers": lambda o, g, i, k: M.ep27()(o.at[27:30].set(0.0), g, i, k)}; res = {}
print("runner lives % / tagged % / runner crashes %. rows: runner, columns: chaser\n" + " "*14 + "".join(f"{c:>16}" for c in ch))
for r, b in B.items():
    res[r] = {}
    for c, f in ch.items():
        ev = np.asarray(M.play(f, M.ours(b[1]), False, 512, 33)[0]); res[r][c] = [round(100*float(x)) for x in (np.isin(ev, (2, 4)).mean(), (ev == 1).mean(), (ev == 3).mean())]
    print(f"{r:14}" + "".join(f"{'/'.join(map(str, v)):>16}" for v in res[r].values()), flush=True)
Path(out).write_text(json.dumps(res, indent=1))
