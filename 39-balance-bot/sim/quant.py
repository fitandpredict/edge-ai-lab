"""Squeeze the weights: symmetric per-layer quantization to N bits (activations stay float, like
int8 weights + float math on Chip). Writes net_<h>_q<bits>.npz for the exam."""
import os, numpy as np, brains as B
RES = os.path.join(os.path.dirname(__file__), "..", "results")

def quantize(net, bits):
    levels = 2 ** (bits - 1) - 1  # int8 → ±127, 4-bit → ±7, 3-bit → ±3, 2-bit → ±1
    out = []
    for W, b in net.layers:
        s = np.abs(W).max() / levels
        out.append((np.round(W / s) * s, b.copy()))  # biases kept in 32 bit, as TFLite Micro does
    return B.Net(out)

if __name__ == "__main__":
    for src in ("net_32", "net_8_s1", "net_4_s1", "net_0"):
        net = B.Net.load(os.path.join(RES, src + ".npz"))
        for bits in (8, 6, 4, 3, 2):
            quantize(net, bits).save(os.path.join(RES, f"{src}_q{bits}.npz"))
