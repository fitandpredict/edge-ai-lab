"""Google's person_detection .tflite on the Mac (LiteRT), same 96x96 preprocessing as pd_bench, over ep 33's frames.

  python tools/mac_pd.py [--set test60.txt|all] [--squash]

A preview of the rematch before Chip runs it; Chip's int8 kernels should give the same scores to within rounding.
--squash resizes the whole 4:3 frame to 96x96 instead of taking the centre square.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STOCK = Path(os.environ.get("STOCK", ROOT.parent / "33-chip-spots-people" / "stock"))  # episode 33's test frames

ap = argparse.ArgumentParser()
ap.add_argument("--set", default="test60.txt")
ap.add_argument("--squash", action="store_true")
a = ap.parse_args()
frames = (sorted(str(p.relative_to(STOCK)) for p in (STOCK / "frames").glob("*/*.jpg")) if a.set == "all"
          else (STOCK / a.set).read_text().split())
it = Interpreter(model_path=str(ROOT / "models" / "person_detect_google_2019_desktop.tflite"))
it.allocate_tensors()
inp, out = it.get_input_details()[0], it.get_output_details()[0]
oscale, ozero = out["quantization"]
(ROOT / "results").mkdir(exist_ok=True)
run = f"mac_google_pd_{'squash' if a.squash else 'crop'}_{Path(a.set).stem}"
with open(ROOT / "results" / f"{run}.jsonl", "w") as f:
    for rel in frames:
        im = Image.open(STOCK / rel)
        g = np.asarray(im.convert("RGB"), dtype=np.uint32)
        y = ((29 * g[..., 2] + 150 * g[..., 1] + 77 * g[..., 0]) >> 8).astype(np.uint8)  # same luma as Chip
        h, w = y.shape
        if not a.squash:
            s = min(w, h)
            y = y[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        y = np.asarray(Image.fromarray(y).resize((96, 96), Image.BOX))
        x = (y.astype(np.int16) - 128).astype(np.int8).reshape(inp["shape"])
        it.set_tensor(inp["index"], x)
        it.invoke()
        o = it.get_tensor(out["index"])[0].astype(np.float32)
        person, no = (o[1] - ozero) * oscale, (o[0] - ozero) * oscale
        f.write(json.dumps({"frame": rel, "person": float(person), "no_person": float(no), "invoke_ms": 0,
                            "prep_ms": 0, "conv_ms": 0, "dc_ms": 0}) + "\n")
print(run, inp["shape"], inp["dtype"], "out q", oscale, ozero)
