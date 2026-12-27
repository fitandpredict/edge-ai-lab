"""Two Crazyflie-sized drones play tag. Physics is episode 27's rigid body (sim/drone_model.py), in plain JAX.

Drone 0 chases, drone 1 runs. A round ends when the chaser gets within TAG_R (tag), either drone hits a wall,
the floor, the ceiling or a pillar (crash), or the clock runs out (the runner wins). Both drones are identical.
All functions take ONE game; vmap them.
"""
import os
from typing import NamedTuple
import jax, jax.numpy as jnp
import drone_model as dm

_f = lambda k, d: float(os.environ.get(k, d))
CFG = dict(TAG_HALF=_f("TAG_HALF", 2.0), TAG_ZHI=_f("TAG_ZHI", 2.2), TAG_RADIUS=_f("TAG_RADIUS", 0.20), CHASER_MAX=_f("CHASER_MAX", 1.0))
HALF, ZLO, ZHI = CFG["TAG_HALF"], 0.05, CFG["TAG_ZHI"]      # default arena: 4 x 4 m, 2.2 m high
CAP = jnp.array([CFG["CHASER_MAX"], 1.0])                   # most motor power each drone may use (a handicap)
TAG_R = CFG["TAG_RADIUS"]                             # centre to centre; the drones are 10 cm across
DT, SUB, H = 0.01, 10, 1000              # 100 Hz brain, 1 ms physics, 10 s rounds
PILLARS = jnp.array([[0.0, 0.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0]]) * HALF/2
PIL_R, BODY_R = 0.15, 0.05
OBS = 34

_I, _M, _Y = jnp.array(dm.INERTIA), jnp.array(dm.MOTOR_XY), jnp.array(dm.YAW_SIGN)


class Drones(NamedTuple):                # leading axis 2: chaser, runner
    p: jax.Array; q: jax.Array; v: jax.Array; w: jax.Array; om: jax.Array; hist: jax.Array
    k: jax.Array                         # thrust scale, per motor (each drone is a bit different every round)


class Game(NamedTuple):
    d: Drones; t: jax.Array


def rot(q):
    w, x, y, z = q
    return jnp.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return jnp.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])


def fly(d, act, cap=1.0):
    """One 10 ms brain step for one drone."""
    pwm = jnp.minimum((jnp.clip(act, -1, 1) + 1) / 2, cap)
    dt = DT / SUB
    ad = jnp.exp(-dm.MOTOR_A * dt)

    def sub(c, _):
        p, q, v, w, om = c
        om = ad*om + (1-ad)*dm.OMEGA_MAX*pwm
        s = jnp.clip(om/dm.OMEGA_MAX, 0, 1.2)
        th = dm.pwm_to_thrust(s) * d.k
        yaw = dm.J_M*dm.MOTOR_A*(dm.OMEGA_MAX*pwm-om)*1e-3 + dm.pwm_to_torque(s)
        f = rot(q)[:, 2]*th.sum()/dm.MASS - jnp.array([0, 0, dm.G])
        tau = jnp.array([(_M[:, 1]*th).sum(), -(_M[:, 0]*th).sum(), (_Y*yaw).sum()])
        v = v + dt*f
        w = w + dt*(tau - jnp.cross(w, _I*w))/_I
        p = p + dt*v
        q = q + 0.5*dt*qmul(q, jnp.concatenate([jnp.zeros(1), w]))
        return (p, q/jnp.linalg.norm(q), v, w, om), None
    (p, q, v, w, om), _ = jax.lax.scan(sub, (d.p, d.q, d.v, d.w, d.om), None, SUB)
    return d._replace(p=p, q=q, v=v, w=w, om=om, hist=jnp.concatenate([act[None], d.hist[:-1]]))


def crashed(p, w, pillars):
    out = (jnp.abs(p[:2]).max() > HALF) | (p[2] < ZLO) | (p[2] > ZHI) | (jnp.linalg.norm(w) > 40)
    hit = (jnp.linalg.norm(PILLARS - p[:2], axis=1) < PIL_R + BODY_R).any()
    return out | (pillars & hit) | jnp.isnan(p).any()


def reset(key, pillars):
    k = jax.random.split(key, 6)
    # opposite sides of the arena, at least ~1.2 m apart
    side = jnp.array([[-1.0], [1.0]])
    x = side * jax.random.uniform(k[0], (2, 1), minval=1.35, maxval=1.7) * HALF/2
    y = jax.random.uniform(k[1], (2, 1), minval=-0.6, maxval=0.6)
    z = jax.random.uniform(k[2], (2, 1), minval=0.7, maxval=1.5)
    xy = jnp.concatenate([x, y], 1)
    a = jax.random.randint(k[3], (), 0, 4) * jnp.pi/2
    R = jnp.array([[jnp.cos(a), -jnp.sin(a)], [jnp.sin(a), jnp.cos(a)]])
    n = jax.random.normal(k[4], (2, 3)) * 0.1
    q = jnp.concatenate([jnp.ones((2, 1)), n], 1)
    d = Drones(jnp.concatenate([xy @ R.T, z], 1), q/jnp.linalg.norm(q, axis=1, keepdims=True), jnp.zeros((2, 3)),
               jnp.zeros((2, 3)), jnp.full((2, 4), dm.HOVER_PWM*dm.OMEGA_MAX), jnp.zeros((2, 3, 4)),
               1 + jax.random.uniform(k[5], (2, 4), minval=-0.05, maxval=0.05))
    return Game(d, jnp.zeros((), jnp.int32))


def observe(g):
    """(2, 34): own position, velocity, attitude, spin, last 3 commands, then where the other drone is and how it moves."""
    d = g.d
    def one(i):
        R = rot(d.q[i]); rel = d.p[1-i] - d.p[i]
        return jnp.concatenate([d.p[i], d.v[i], R[:, 0], R[:, 1], d.w[i], d.hist[i].reshape(-1), rel,
                                d.v[1-i] - d.v[i], jnp.linalg.norm(rel)[None]])
    return jnp.stack([one(0), one(1)])


def step(g, act, pillars):
    """-> game, rewards (2,), ended, timeout, event. event: 0 none, 1 tag, 2 chaser crashed, 3 runner crashed, 4 time."""
    d0 = jnp.linalg.norm(g.d.p[1] - g.d.p[0])
    d = jax.vmap(fly)(g.d, act, CAP)
    g2 = Game(d, g.t + 1)
    dist = jnp.linalg.norm(d.p[1] - d.p[0])
    c = jax.vmap(crashed, (0, 0, None))(d.p, d.w, pillars)
    tag = (dist < TAG_R) & ~c.any()
    over = tag | c.any()
    time = (g2.t >= H) & ~over
    smooth = -0.002*jnp.linalg.norm(d.w, axis=1) - 0.01*((act - g.d.hist[:, 0])**2).sum(1)
    closing = 2.0*(d0 - dist)
    r = jnp.array([closing - 0.01, -closing + 0.03]) + smooth
    r = r + tag*jnp.array([10.0, -10.0]) - 10.0*c
    ev = jnp.where(tag, 1, jnp.where(c[0], 2, jnp.where(c[1], 3, jnp.where(time, 4, 0))))
    return g2, jnp.nan_to_num(r, nan=-10.0), over | time, time, ev
