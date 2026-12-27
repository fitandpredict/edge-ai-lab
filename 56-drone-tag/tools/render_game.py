"""Replay real recorded games in MuJoCo as a quick preview (the video itself will use three.js).

  python tools/render_game.py results/runs/fair out.mp4 snap_07 [snap_10 ...]
For each stage it plays 64 games and shows the longest of them, slowed to half speed.
"""
import os, sys, json, subprocess
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.update({k: str(v) for k, v in json.loads((Path(sys.argv[1])/"arena.json").read_text()).items()})   # their own arena
import matches as M, tag_env as E, drone_model as dm
import numpy as np, mujoco

W, H, FPS, SLOW, TRAIL = 1280, 720, 50, 2, 70


def scene(pil):
    h, z = E.HALF, E.ZHI
    def drone(n, c):
        arms = "".join(f'<geom type="capsule" fromto="0 0 0 {x*1.6} {y*1.6} 0" size=".006" rgba=".95 .95 .97 1"/><geom type="cylinder" pos="{x*1.6} {y*1.6} .012" size=".04 .003" rgba="{c} .75"/>' for x, y in dm.MOTOR_XY)
        return f'<body name="{n}" mocap="true"><geom type="box" size=".03 .03 .012" rgba="{c} 1"/>{arms}</body>'
    posts = "".join(f'<geom type="cylinder" pos="{x} {y} {z/2}" size="{E.PIL_R} {z/2}" rgba=".98 .78 .25 1"/>' for x, y in np.asarray(E.PILLARS)) if pil else ""
    rails = "".join(f'<geom type="capsule" fromto="{a} {b}" size=".012" rgba=".35 .4 .5 1"/>' for a, b in
        [(f"{sx*h} {-h} {q}", f"{sx*h} {h} {q}") for sx in (-1, 1) for q in (0, z)] + [(f"{-h} {sy*h} {q}", f"{h} {sy*h} {q}") for sy in (-1, 1) for q in (0, z)]
        + [(f"{sx*h} {sy*h} 0", f"{sx*h} {sy*h} {z}") for sx in (-1, 1) for sy in (-1, 1)])
    return f'''<mujoco><visual><headlight ambient=".5 .5 .5" diffuse=".35 .35 .35" specular="0 0 0"/><quality shadowsize="4096"/><global offwidth="{W}" offheight="{H}"/></visual>
<asset><texture name="s" type="skybox" builtin="gradient" rgb1=".55 .78 1" rgb2=".93 .97 1" width="256" height="256"/><texture name="g" type="2d" builtin="checker" rgb1=".93 .95 .97" rgb2=".84 .88 .92" width="256" height="256"/><material name="f" texture="g" texrepeat="6 6" specular="0"/></asset>
<worldbody><light pos="1 -1 8" dir="-.1 .1 -1" diffuse=".55 .55 .55" castshadow="true"/><geom type="plane" size="{h} {h} .1" material="f"/>{rails}{posts}{drone("c", ".93 .18 .16")}{drone("r", ".12 .42 .96")}</worldbody></mujoco>'''


def main():
    run, out = Path(sys.argv[1]), sys.argv[2]; ff = None
    for nm in sys.argv[3:]:
        b, steps, pil = M.load(run/f"{nm}.npz")
        ev, t, tr = M.play(M.ours(b[0]), M.ours(b[1]), pil, 64, 3, True)
        ev, t = np.asarray(ev), np.asarray(t); tagged = np.where(ev == 1)[0]
        g = tagged[t[tagged].argmax()] if len(tagged) else t.argmax()
        P, Q = np.asarray(tr[0][g]), np.asarray(tr[1][g]); T = int(round(t[g]/E.DT))
        print(nm, f"{steps/1e6:.0f}M steps, game {g}: {['?','tag','chaser crash','runner crash','survived'][ev[g]]} at {t[g]:.2f} s", flush=True)
        m = mujoco.MjModel.from_xml_string(scene(pil)); d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W, max_geom=4000)
        cam = mujoco.MjvCamera(); cam.lookat[:] = P[0].mean(0); cam.azimuth, cam.elevation, cam.distance = 125, -18, 5.2
        if ff is None:
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", out], stdin=subprocess.PIPE)
        for f in range(int(T*SLOW*FPS*E.DT) + FPS//2):
            k = min(int(f/(SLOW*FPS*E.DT)), T-1); d.mocap_pos[:], d.mocap_quat[:] = P[k], Q[k]; mujoco.mj_forward(m, d)
            mid, gap = P[k].mean(0), np.linalg.norm(P[k, 0]-P[k, 1])
            cam.lookat[:] += .05*(mid-cam.lookat); cam.distance += .04*(np.clip(2.6+1.1*gap, 2.8, 6.5)-cam.distance); cam.azimuth += .06
            r.update_scene(d, cam); sc = r.scene
            for i, c in ((0, (.93, .18, .16)), (1, (.12, .42, .96))):
                for j in range(max(2, k-TRAIL), k, 2):
                    if sc.ngeom >= sc.maxgeom: break
                    a = (j-(k-TRAIL))/TRAIL
                    ge = sc.geoms[sc.ngeom]; mujoco.mjv_initGeom(ge, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array([*c, .7*a], np.float32))
                    mujoco.mjv_connector(ge, mujoco.mjtGeom.mjGEOM_CAPSULE, .004+.007*a, P[j-2, i].astype(np.float64), P[j, i].astype(np.float64)); sc.ngeom += 1
            ff.stdin.write(r.render().tobytes())
        r.close()
    ff.stdin.close(); ff.wait()


if __name__ == "__main__": main()
