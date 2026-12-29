"""Experiment 5/6. Figure 1 overview and native-size rear chase cameras."""

from itertools import product
import json
import numpy as np
import mujoco as mj
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from analysis.sortieflow.plotting.style import apply_style
from .locked_scenes import World, OUT, START, GOAL, MAP_SHA256, MOTION_SHA256
from .plot_local_replanning import make_model, geom, line

apply_style()
SIDE, GAP = 1000, 24
WIDTH = 3 * SIDE + 2 * GAP
HEIGHT = 1560
LOCAL = 800
ACT, RET, OLD, NEW, MOT, CF = "#004BAF", "#A43B0E", "#ED8200", "#67309F", "#B3164D", "#007353"


def read(name):
    return json.loads((OUT / name).read_bytes())


def tracks(sc, path, color, pen, dashed=False):
    if len(path) < 2:
        return
    n = sc.ngeom
    line(sc, path, color, pen, dashed)
    for i in range(n, sc.ngeom):
        sc.geoms[i].emission = 0.16


def motion(sc, w, t, overview):
    if w.kind != "dynamic":
        return []
    eye = sc.camera[0]
    center = np.mean([e.pos for e in sc.camera], axis=0)
    horizontal = np.cross(eye.forward, eye.up)

    def project(pt):
        delta = pt - center
        scale = (
            HEIGHT / (-2 * eye.frustum_bottom)
            if overview
            else LOCAL * eye.frustum_near / (-2 * eye.frustum_bottom * (delta @ eye.forward))
        )
        return scale * np.array([delta @ horizontal, -delta @ eye.up])

    result = []
    for j, box in enumerate(w.at(t)[54:]):
        if not overview and j != 1:
            continue
        x, y, z = box[:3]
        h = z + box[5] + 2 if overview else (20.0 if t == 22.0 else 61.0)
        m = w.base[54 + j, 1]
        a = w.amplitude[j]
        # Use measured scene displacement for the drawing only, never for planning.
        dt = 0.001
        y0, y1 = (w.at(t + offset)[54 + j, 1] for offset in (-dt, dt))
        here = project([x, y, h])
        delta = project([x, y1, h]) - project([x, y0, h])
        assert np.sign(y1 - y0) == np.sign(np.cos(w.omega[j] * t + w.phase[j]))
        result.append((project([x, m - a, h]), here, project([x, m + a, h]), delta))
    return result


def mark_motion(ax, shape, items):
    from matplotlib.patches import Polygon

    # Every panel uses 300 image pixels per inch. Use one rigid, centred glyph.
    glyph = np.array([[-25, -5], [4, -5], [4, -12], [25, 0], [4, 12], [4, 5], [-25, 5]])
    for lo, center, hi, delta in items:
        start, here, end = np.array([lo, center, hi]) + (np.array(shape[:2][::-1]) - 1) / 2
        ax.plot(
            *np.stack([start, end]).T, color="#bc2559", lw=5, alpha=0.38, solid_capstyle="round"
        )
        if np.linalg.norm(delta) < 1e-8:
            continue
        u, v = delta / np.linalg.norm(delta)
        points = here + glyph @ np.array([[u, v], [-v, u]])
        assert np.dot(points[3] - here, delta) > 0
        ax.add_patch(
            Polygon(
                points, closed=True, fc="#701038", ec="white", lw=0.72, joinstyle="round", zorder=5
            )
        )


def overview(w, t, groups):
    # Same lighting, box material, projection and 7 m padding as Fig. 1.
    boxes = w.at(t)
    xml = [
        """<mujoco><visual><global offwidth="3048" offheight="1560"/>
        <headlight ambient=".61 .62 .63" diffuse=".21 .21 .21" specular="0 0 0"/>
        <quality shadowsize="4096" offsamples="4"/><map znear=".001" zfar="12" shadowscale="1" shadowclip="1.25"/>
        </visual><worldbody>
        <light directional="true" pos="0 0 500" dir=".14 -.15 -1" diffuse=".28 .28 .28" specular="0 0 0"/>
        <geom type="plane" size="0 0 1" rgba=".84 .855 .865 1"/>"""
    ]
    for k, b in enumerate(boxes):
        rgb = ".64 .69 .73" if k < 54 else ".75 .12 .33"
        xml.append(
            '<geom type="box" pos="{}" size="{}" rgba="{} 1"/>'.format(
                " ".join(map(str, b[:3])), " ".join(map(str, b[3:])), rgb
            )
        )
    model = mj.MjModel.from_xml_string("".join(xml) + "</worldbody></mujoco>")
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    cam = mj.MjvCamera()
    cam.orthographic = 1
    cam.azimuth, cam.elevation, cam.distance = 95, -49, 900
    cam.lookat[:] = 0
    corners = np.array(list(product([-1, 1], repeat=3)))
    pts = np.vstack([b[:3] + b[3:] * corners for b in boxes] + [p for p, c, dash in groups])
    with mj.Renderer(model, HEIGHT, WIDTH, max_geom=8000) as r:
        r.update_scene(d, cam)
        eye = r.scene.camera[0]
        basis = np.stack([np.cross(eye.forward, eye.up), eye.up], axis=1)
        uv = pts @ basis
        lo, hi = uv.min(0) - 7, uv.max(0) + 7
        mid = 0.5 * (lo + hi)
        cam.lookat[:] = basis @ mid
        r.update_scene(d, cam)
        h = max((hi[0] - lo[0] + 12) * HEIGHT / WIDTH, hi[1] - lo[1] + 16)
        for eye in r.scene.camera:
            eye.orthographic = 1
            eye.frustum_top = h / 2
            eye.frustum_bottom = -h / 2
            eye.frustum_center = 0
        for route, c, dash in groups:
            tracks(r.scene, route, c, 1.55 if not dash else 1.2, dash)
        marks = motion(r.scene, w, t, True)
        if w.kind == "dynamic":
            # Mark the return point.
            geom(r.scene, mj.mjtGeom.mjGEOM_SPHERE, groups[0][0][-1], [3.5] * 3, ACT)
        image = r.render().copy()
    crop = max(0, int(HEIGHT * 0.5 * (1 - (hi[1] - lo[1] + 16) / h)))
    return image[crop : HEIGHT - crop], marks


def trail(sc, path, col, p, dash=False):
    # World coordinates only. Use a thin line close to the aircraft.
    for j, (a, b) in enumerate(zip(path, path[1:])):
        if dash and j % 4 >= 2:
            continue
        if np.linalg.norm(a - b) < 1e-7:
            continue
        width = min(0.31, 0.018 + 0.0058 * np.linalg.norm(a - p))
        geom(sc, mj.mjtGeom.mjGEOM_CAPSULE, a, [width * (1.35 if dash else 1), 0, 0], col, end=b)


def chase(model, r, w, q, k, forward, history_color, highlight=(), candidate=None):
    d = mj.MjData(model)
    d.qpos[:] = q[k * 25]
    mj.mj_forward(model, d)
    p = d.qpos[:3].copy()
    v = p - q[k * 25 - 1, :3]
    angle = np.arctan2(v[1], v[0])
    unit = np.array([np.cos(angle), np.sin(angle), 0.0])
    # Viewpoint is behind the measured direction of travel. Horizon stays level.
    eye = p - unit * 2.85 + [0, 0, 1.55]
    aim = p + unit * 6.8 + [0, 0, 0.06]
    cam = mj.MjvCamera()
    cam.orthographic = 0
    cam.azimuth = np.rad2deg(angle)
    if w.kind == "dynamic":
        # Actual camera positions in ENU, with the aircraft at native scale.
        az, tilt, side, dist = {
            96: (16, 10, 0, 3.25),
            171: (16, 22, -12, 4),
            220: (89, 26, -23, 3.45),
        }[k]

        def ray(a):
            a = np.deg2rad(a)
            return np.array([np.cos(a), np.sin(a), 0.0])

        eye = p - dist * ray(az + side) + [0, 0, dist * np.tan(np.deg2rad(tilt + 23))]
        aim = eye + 10 * ray(az) - [0, 0, 10 * np.tan(np.deg2rad(tilt))]
        cam.azimuth = az
    cam.elevation = np.rad2deg(np.arctan2(aim[2] - eye[2], np.linalg.norm((aim - eye)[:2])))
    cam.distance = np.linalg.norm(aim - eye)
    cam.lookat[:] = aim
    r.update_scene(d, cam)
    sc = r.scene
    sc.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    for g in sc.geoms[: sc.ngeom]:
        if g.type == mj.mjtGeom.mjGEOM_MESH:
            g.matid = -1
            name = model.geom(g.objid).name
            g.rgba[:] = [
                *to_rgb("#F8A62F" if "elevon" in name or "rudder" in name else "#10385B"),
                1,
            ]
    boxes = w.at(k * 0.1)
    blockers = []
    if w.kind == "dynamic":
        ray = np.linspace(eye, boxes[55, :3], 501)
        blockers = np.flatnonzero(
            ((np.abs(ray[:, None] - boxes[None, :54, :3]) - boxes[None, :54, 3:]).max(2) < 0).any(0)
        )
        # Fade obstacles that obscure either route.
        rays = [ray]
        for path in [forward, candidate]:
            if path is None:
                continue
            for end in path[::6]:
                if np.linalg.norm(end - p) < 115:
                    rays.append(np.linspace(eye, end, 90))
        samples = np.vstack(rays)
        blockers = np.flatnonzero(
            (
                (np.abs(samples[:, None] - boxes[None, :54, :3]) - boxes[None, :54, 3:]).max(2) < 0
            ).any(0)
        )
    for i, b in enumerate(boxes):
        col = MOT if i >= 54 else "#738FA7" if i in highlight else "#A0AFBB"
        geom(sc, mj.mjtGeom.mjGEOM_BOX, b[:3], b[3:], col, 0.065 if i in blockers else 1.0)
    marks = motion(sc, w, k * 0.1, False)
    trail(sc, q[: k * 25 - 6 : 5, :3], history_color, p)
    trail(sc, forward, OLD, p)
    if candidate is not None:
        trail(sc, candidate, NEW, p, True)
    return r.render().copy(), marks
