"""Puts a trained Insider into the firmware: python mac/export_insider.py NET.npz"""
import sys
from pathlib import Path
import numpy as np
w = np.load(sys.argv[1])["w"].astype(np.float32)
out = Path(__file__).resolve().parents[1] / "firmware/doom/components/arena/insider_net.h"
out.write_text("// Trained by mac/train_insider.py\n#pragma once\n#define INSIDER_IN 44\n#define INSIDER_HIDDEN 32\n#define INSIDER_OUT 13\n"
               f"static const float insider_net[{len(w)}] = {{{', '.join(float(x).hex() + 'f' for x in w)}}};\n")
print(len(w), "weights,", w.nbytes, "bytes")
