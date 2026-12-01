"""Retrain the small rungs with 3 seeds each, to see how much luck is in the ladder."""
import os, learn
S, U = learn.load_data()
for h in (8, 4, 3, 2, 1, 0):
    for sd in (1, 2, 3):
        net, mse = learn.train(h, S, U, seed=sd)
        net.save(os.path.join(learn.OUT, f"net_{h}_s{sd}.npz"))
        print(h, sd, round(mse, 5), flush=True)
