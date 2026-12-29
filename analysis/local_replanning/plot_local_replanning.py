"""MuJoCo snapshots with measured poses, original plans and command-time sensing."""

import json
from pathlib import Path
import numpy as np
import mujoco as mj
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from scenes.aircraft_scene import compose_aircraft_scene_xml
from scenes.scene_spec import SceneSpec
from .locked_scenes import World, START, GOAL

ROOT = Path(__file__).resolve().parents[2]

mpl.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "pdf.fonttype": 42})
ACT, OLD, NEW, FAN, MOT = "#003DA5", "#E97900", "#007954", "#7046AA", "#B51352"
# All four axes use the same physical scale per rendered pixel on the page.
SIDE, GAP, TOP = 1000, 24, 1200
WIDTH = SIDE * 3 + GAP * 2
RETURN = "#AC401A"


def geom(scene, kind, p, size, color, alpha=1.0, end=None):
    g = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(
        g,
        kind,
        np.array(size, float),
        np.array(p, float),
        np.eye(3).ravel(),
        np.array([*to_rgb(color), alpha], np.float32),
    )
    if end is not None:
        mj.mjv_connector(g, kind, size[0], np.array(p, float), np.array(end, float))
    g.category = mj.mjtCatBit.mjCAT_DECOR
    g.specular = 0
    g.emission = 0.22 if end is not None else 0.06
    scene.ngeom += 1


def line(scene, path, color, r, dash=False):
    path = np.asarray(path)
    for i, (p, q) in enumerate(zip(path, path[1:])):
        if (dash and i % 4 >= 2) or np.linalg.norm(p - q) < 1e-6:
            continue
        geom(scene, mj.mjtGeom.mjGEOM_CAPSULE, p, [r, 0, 0], color, end=q)


def make_model():
    xml = compose_aircraft_scene_xml(SceneSpec(), ROOT / "model/plane_native_surfaces.xml")
    xml = xml.replace(
        "<asset>",
        '<asset><texture type="skybox" builtin="gradient" rgb1=".54 .74 .90" rgb2=".93 .96 1" width="256" height="1536"/>',
        1,
    )
    assets = {"meshes/" + p.name: p.read_bytes() for p in (ROOT / "model/meshes").glob("*.obj")}
    m = mj.MjModel.from_xml_string(xml, assets)
    m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, TOP
    m.vis.map.znear, m.vis.map.zfar = 0.00001, 30
    m.geom_matid[0] = -1
    m.geom_size[0, :2] = 0
    m.geom_rgba[0] = [0.80, 0.83, 0.85, 1]
    m.light_diffuse[:] *= 0.45
    m.vis.headlight.ambient[:] = [0.46, 0.46, 0.46]
    m.vis.headlight.diffuse[:] = [0.25, 0.25, 0.25]
    return m
