"""Run a brain on the MuJoCo robot: sensors in, torque out at 100 Hz, pushes from outside.

    run(brain, pushes=[(t, impulse_Ns)], ...) -> dict with the trace and whether it fell
"""

import numpy as np
import mujoco

import robot as R

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = mujoco.MjModel.from_xml_string(R.model_xml())
    return _MODEL


def read_state(m, d):
    """What the IMU + wheel encoders would report, in the brain's 4-number format."""
    zx, zz = d.xmat[1][2], d.xmat[1][8]  # body z-axis, world x and z components
    pitch = np.arctan2(zx, zz)
    pitch_rate = d.qvel[4]  # free joint angular velocity, body frame y (≈ pitch axis)
    wl, wr = d.qvel[6], d.qvel[7]
    # Encoders measure wheel angle relative to the body; add pitch rate back for ground speed.
    wheel_ground = 0.5 * (wl + wr) + pitch_rate
    vel = wheel_ground * R.R_WHEEL
    pos = 0.5 * (d.qpos[7] + d.qpos[8]) * R.R_WHEEL + pitch * R.R_WHEEL
    return np.array([pitch, pitch_rate, pos, vel]), 0.5 * (wl + wr)


FALL = 1.45  # rad: chassis on the floor
PUSH_DUR = 0.1  # s, every push is a 100 ms shove at the centre of mass


def run(brain, seconds=6.0, pushes=(), start_pitch=0.0, noise=True, seed=0, delay_steps=0,
        record=False, mass_scale=1.0, edge=None, real_table=False, tail=0.5):
    """edge: table half-length in m. Rolling past +/-edge counts as falling off the table.
    real_table: model the table as a box with a 0.75 m drop (for replays); tail: seconds simulated after a fall."""
    m = model() if not real_table else mujoco.MjModel.from_xml_string(R.model_xml(table=edge))
    if mass_scale != 1.0:
        m = mujoco.MjModel.from_xml_string(R.model_xml())
        m.body_mass[1] *= mass_scale
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    # Start: tilted by start_pitch about the axle.
    d.qpos[3:7] = [np.cos(start_pitch / 2), 0, np.sin(start_pitch / 2), 0]
    mujoco.mj_forward(m, d)
    brain.reset()
    sub = int(round(R.DT / m.opt.timestep))
    queue = [0.0] * delay_steps
    trace, fell_at = [], None
    u = 0.0
    for k in range(int(seconds * R.HZ)):
        t = k * R.DT
        s, rel = read_state(m, d)
        off = edge is not None and abs(d.qpos[0]) > edge
        if (abs(s[0]) > FALL or off) and fell_at is None:
            fell_at = t
        if fell_at is not None and t > fell_at + tail:
            break
        obs = s + (rng.normal(0, [0.003, 0.03, 0.002, 0.01]) if noise else 0)
        cmd = brain(obs) if fell_at is None else 0.0
        queue.append(cmd)
        cmd = queue.pop(0)
        for _ in range(sub):
            rel = 0.5 * (d.qvel[6] + d.qvel[7])
            tau = R.motor_limit(cmd, rel) - R.VISCOUS * rel
            d.ctrl[:] = tau / 2
            f = 0.0
            for (tp, imp) in pushes:
                if tp <= d.time < tp + PUSH_DUR:
                    f += imp / PUSH_DUR
            d.xfrc_applied[1, 0] = f
            mujoco.mj_step(m, d)
        u = cmd
        if record:
            trace.append(dict(t=round(t, 3), pitch=float(s[0]), rate=float(s[1]), x=float(s[2]), v=float(s[3]),
                              u=float(u), qpos=d.qpos[:9].tolist()))
        else:
            trace.append((t, *s, u))
    return dict(fell=fell_at is not None, fell_at=fell_at, trace=trace)


def max_push(brain, lo=0.0, hi=1.2, tol=0.01, direction=1, seconds=4.0, **kw):
    """Biggest shove (N·s, 100 ms at the centre of mass) the brain survives, by bisection.
    Survive = still standing 4 s later. Checks 3 noise seeds at each level."""
    def ok(imp):
        return all(not run(brain, seconds, pushes=[(0.5, direction * imp)], seed=sd, **kw)["fell"]
                   for sd in range(3))
    if not ok(lo):
        return 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo
