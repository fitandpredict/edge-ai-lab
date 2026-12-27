# 56 · I Taught Two AI Drones to Play Tag

Two simulated drones learn tag by playing each other. Red chases, Blue runs. Both brains then play the final on one ESP32-S3.
It's all a simulation: nothing here has flown a real drone.

- `sim/tag_env.py`: the game (two 44.5 g drones, a 20 cm tag, 10 s rounds). `sim/drone_model.py`: the physics
- `colab/train_tag.py`: self-play training with PPO, 4,096 games at once
- `tools/`: the tests in the video. `alone.py` leaves Blue with a Red that never chases
- `firmware/tag_brains/`: both brains on the ESP32-S3
- `RESULTS.md`: every number we measured, and what we don't claim. `results/`: the raw outputs and the pair that played the final

## Train a pair

Needs Python with `jax` and `numpy`. About 18 minutes on an Apple M5 laptop. Run from this folder:

```bash
PYTHONPATH=sim TAG_HALF=3 TAG_ZHI=3 CHASER_MAX=0.85 python colab/train_tag.py --name fair --iters 760 --snaps 20 --out results/runs
```

Add `--idle` for the fix: in one practice game in eight, Red only hovers.

`RESULTS.md` mentions runs whose files aren't here, to keep the download small. Train them again to repeat those tables.
