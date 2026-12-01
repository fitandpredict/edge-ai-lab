"""The balancing robot: one set of constants, two physics models.

1. `model_xml()` builds a MuJoCo robot (3D body, two wheels on hinges, floor contact). This is the
   "real world" every controller is tested in.
2. `dyn()` is the textbook planar wheeled-inverted-pendulum the controllers *think* the robot is.
   LQR is designed on it and the MPC planner imagines its futures with it. It is not the same
   physics as MuJoCo (no contact, no tyre slip, planar), so every result is a model-to-world transfer.

State (what every brain sees, like an IMU + wheel encoders would give):
    s = [pitch rad (forward lean +), pitch rate rad/s, position m, velocity m/s]
Action: total wheel torque in N·m (split equally over both wheels), limited by the motors.
"""

import numpy as np

# ---- A small ESP32 balancing robot (hobby scale: two N20-class gear motors, 18650 pack) ----
M_BODY = 0.60      # kg, body + battery + board
L_COM = 0.09       # m, axle to body centre of mass
BODY_H = 0.20      # m, body box height (for inertia and drawing)
BODY_W = 0.09      # m, front-to-back depth
BODY_SIDE = 0.12   # m, side to side
I_BODY = M_BODY * (BODY_H**2 + BODY_W**2) / 12  # about its own COM (pitch axis)
R_WHEEL = 0.034    # m
M_WHEEL = 0.035    # kg each
I_WHEEL = 0.5 * M_WHEEL * R_WHEEL**2  # each
G = 9.81

# Motors (both together, at the wheel): torque falls linearly with speed (back-EMF).
STALL_TORQUE = 0.36   # N·m total
NO_LOAD_SPEED = 45.0  # rad/s at the wheel (~430 rpm, top speed ~1.5 m/s)
VISCOUS = 0.002       # N·m per rad/s, gearbox drag
HZ = 100              # control rate for every brain
DT = 1.0 / HZ


def motor_limit(u, wheel_rel_speed):
    """Clip a requested torque to what the motors can give at this speed."""
    w = wheel_rel_speed
    hi = STALL_TORQUE * np.clip(1 - w / NO_LOAD_SPEED, 0, 2)   # driving forward gets weaker as it spins forward
    lo = -STALL_TORQUE * np.clip(1 + w / NO_LOAD_SPEED, 0, 2)
    return np.clip(u, lo, hi)


# ---------------- planar model (vectorised over a batch) ----------------
_mt = M_BODY + 2 * M_WHEEL
_a11 = _mt * R_WHEEL**2 + 2 * I_WHEEL
_a22 = M_BODY * L_COM**2 + I_BODY
_mrl = M_BODY * R_WHEEL * L_COM


def dyn(s, u):
    """ds/dt for states s (..., 4) under requested torques u (...). Motor limits applied inside."""
    th, thd, x, xd = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    phid = xd / R_WHEEL
    rel = phid - thd
    tau = motor_limit(u, rel) - VISCOUS * rel
    c, sn = np.cos(th), np.sin(th)
    a12 = _mrl * c
    b1 = tau + _mrl * sn * thd**2
    b2 = -tau + M_BODY * G * L_COM * sn
    det = _a11 * _a22 - a12 * a12
    phidd = (_a22 * b1 - a12 * b2) / det
    thdd = (_a11 * b2 - a12 * b1) / det
    return np.stack([thd, thdd, xd, phidd * R_WHEEL], -1)


def step(s, u, dt=DT, sub=4):
    """Integrate the planar model for one control step (RK2 midpoint, `sub` substeps)."""
    h = dt / sub
    for _ in range(sub):
        k1 = dyn(s, u)
        s = s + h * dyn(s + 0.5 * h * k1, u)
    return s


def linearize():
    """A, B of the planar model at upright, by finite differences (motor limits inactive there)."""
    eps = 1e-6
    s0 = np.zeros(4)
    A = np.zeros((4, 4))
    for i in range(4):
        d = np.zeros(4); d[i] = eps
        A[:, i] = (dyn(s0 + d, 0.0) - dyn(s0 - d, 0.0)) / (2 * eps)
    B = ((dyn(s0, eps) - dyn(s0, -eps)) / (2 * eps)).reshape(4, 1)
    return A, B


# ---------------- MuJoCo robot ----------------
TABLE_H = 0.75  # m, table height when a real table is modelled


def model_xml(floor_friction=1.0, table=None):
    """table: half-length in m of a real table (top at z = 0, floor 0.75 m below), so rolling off it is real physics."""
    hw = BODY_SIDE / 2 + 0.012
    if table is None:
        ground = f'<geom name="floor" type="plane" size="50 50 0.1" material="grid" friction="{floor_friction} 0.005 0.0001"/>'
    else:
        ground = (f'<geom name="floor" type="plane" pos="0 0 {-TABLE_H}" size="50 50 0.1" material="grid"/>'
                  f'<geom name="table" type="box" pos="0 0 {-TABLE_H / 2}" size="{table} 0.4 {TABLE_H / 2}" rgba=".55 .4 .28 1" '
                  f'friction="{floor_friction} 0.005 0.0001"/>')
    return f"""
<mujoco model="balance_bot">
  <compiler angle="radian"/>
  <option timestep="0.001" integrator="implicitfast" gravity="0 0 -{G}"/>
  <visual><global offwidth="1920" offheight="1080"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".92 .93 .95" rgb2=".84 .86 .9" width="512" height="512"/>
    <material name="grid" texture="grid" texrepeat="40 40" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 -1 3" dir="0 0.3 -1" diffuse=".9 .9 .9"/>
    {ground}
    <body name="body" pos="0 0 {R_WHEEL}">
      <freejoint name="root"/>
      <!-- body: the axle is at this body's origin, the box COM sits L_COM above it -->
      <geom name="chassis" type="box" pos="0 0 {L_COM}" size="{BODY_W/2} {BODY_SIDE/2} {BODY_H/2}"
            mass="{M_BODY}" rgba=".12 .14 .2 1"/>
      <site name="imu" pos="0 0 {L_COM}"/>
      <site name="push" pos="0 0 {L_COM}"/>
      <body name="wheel_l" pos="0 {hw} 0">
        <joint name="wl" type="hinge" axis="0 1 0" damping="0"/>
        <geom type="cylinder" size="{R_WHEEL} 0.008" euler="1.5708 0 0" mass="{M_WHEEL}" rgba=".95 .75 .1 1"
              friction="{floor_friction} 0.005 0.0001" condim="3"/>
      </body>
      <body name="wheel_r" pos="0 {-hw} 0">
        <joint name="wr" type="hinge" axis="0 1 0" damping="0"/>
        <geom type="cylinder" size="{R_WHEEL} 0.008" euler="1.5708 0 0" mass="{M_WHEEL}" rgba=".95 .75 .1 1"
              friction="{floor_friction} 0.005 0.0001" condim="3"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="ml" joint="wl" gear="1" ctrlrange="-1 1"/>
    <motor name="mr" joint="wr" gear="1" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""
