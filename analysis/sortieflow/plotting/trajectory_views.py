"""Figures 2 and 6. Matched orthographic views of the stored plans and flights."""

from .common import *
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from itertools import product
import mujoco as mj


def trail(scene, points, color, width, stride, eye=None):
    points = points[np.unique(np.r_[np.arange(0, len(points), stride), len(points) - 1])]
    for a, b in zip(points[:-1], points[1:]):
        if np.linalg.norm(b - a) < 0.001:
            continue
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            g,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([*color, 1.0], np.float32),
        )
        radius = width
        if eye is not None:
            # Limit foreshortening of the path strokes in the distance.
            radius *= np.clip(np.linalg.norm(a - eye) / 8.0, 0.52, 4.0)
        mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scene.ngeom += 1


def render(seed):
    task = json.loads(
        (ROOT / f"analysis/four_experiments/data/paired_maps/city54/maps/{seed}.json").read_bytes()
    )
    boxes = [
        (np.array([o["x_m"], o["y_m"], o["z_m"]]), np.array([o["sx_m"], o["sy_m"], o["sz_m"]]) / 2)
        for o in task["scene"]["obstacles"]
    ]
    plans = {r.method: planned(r) for r in cases(seed)}
    flight = seed == 4180
    routes = {
        r.method: [np.load(ROOT / r.trace_path)["positions_enu"] if flight else plans[r.method]]
        for r in cases(seed)
    }
    corners = np.array(list(product([-1, 1], repeat=3)))
    points = np.vstack(
        [c + h * corners for c, h in boxes] + [p for legs in routes.values() for p in legs]
    )
    xml = [
        """<mujoco><visual><global offwidth="1800" offheight="800"/>
        <headlight ambient=".61 .62 .63" diffuse=".21 .21 .21" specular="0 0 0"/>
        <quality shadowsize="4096" offsamples="4"/><map znear=".001" zfar="12" shadowscale="1" shadowclip="1"/>
        </visual><worldbody>
        <light directional="true" pos="0 0 500" dir=".14 -.15 -1" diffuse=".28 .28 .28" specular="0 0 0"/>
        <geom type="plane" size="0 0 1" rgba=".84 .855 .865 1"/>"""
    ]
    for c, h in boxes:
        xyz = " ".join(map(str, c))
        size = " ".join(map(str, h))
        xml.append(f'<geom type="box" pos="{xyz}" size="{size}" rgba=".64 .69 .73 1"/>')
    model = mj.MjModel.from_xml_string("".join(xml) + "</worldbody></mujoco>")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    views = []
    for angle in (-49,):
        camera = mj.MjvCamera()
        camera.orthographic = 1
        camera.azimuth, camera.elevation, camera.distance = 95, angle, 900
        camera.lookat[:] = 0
        with mj.Renderer(model, 800, 1800, max_geom=6000) as renderer:
            renderer.update_scene(data, camera)
            cam = renderer.scene.camera[0]
            basis = np.stack([np.cross(cam.forward, cam.up), cam.up], axis=1)
            uv = points @ basis
            low, high = uv.min(0) - 7, uv.max(0) + 7
            mid = (low + high) / 2
            camera.lookat[:] = basis @ mid
            renderer.update_scene(data, camera)
            width = high[0] - low[0]
            height = width * 800 / 1800
            assert high[1] - low[1] <= height
            for eye in renderer.scene.camera:
                eye.orthographic = 1
                eye.frustum_top = height / 2
                eye.frustum_bottom = -height / 2
                eye.frustum_center = 0
            images = {}
            buildings = renderer.scene.ngeom
            for method, legs in routes.items():
                renderer.scene.ngeom = buildings
                for leg in legs:
                    trail(
                        renderer.scene, leg, to_rgb(COLORS[method]), 1.55, max(1, len(leg) // 750)
                    )
                for k in range(buildings, renderer.scene.ngeom):
                    geom = renderer.scene.geoms[k]
                    geom.category = mj.mjtCatBit.mjCAT_DECOR
                    geom.specular = 0
                    geom.emission = 0.16
                images[method] = renderer.render().copy()
            extent = (low[0], high[0], mid[1] - height / 2, mid[1] + height / 2)
            views.append((basis, images, extent, low, high))
    fig, axes = plt.subplots(2, 4, figsize=(10, 2.86), gridspec_kw={"height_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.066, right=0.995, top=0.89, bottom=0.17, wspace=0.052, hspace=0.06)
    for col, key in enumerate(METHODS):
        top, flat = axes[:, col]
        top.imshow(views[0][1][key])
        top.axis("off")
        top.set_title(METHODS[key], color=COLORS[key], fontsize=11, pad=2)
        for c, h in boxes:
            flat.add_patch(
                Rectangle(c[:2] - h[:2], *(2 * h[:2]), fc="#c3cbd1", ec="#818b95", lw=0.35)
            )
        flat.plot(*routes[key][0][:, :2].T, color=COLORS[key], lw=1.35)
        if flight:
            flat.plot(*plans[key][:, :2].T, color="#252728", lw=0.65, ls="--")
            i = round(pd.read_csv(TD / "flight_metrics.csv").iloc[col].closest_time_s / 0.004)
            flat.scatter(
                *routes[key][0][i, :2], s=28, facecolor="none", edgecolor=COLORS[key], lw=1
            )
        flat.set(
            xlim=(-355, 355),
            ylim=(-125, 125),
            aspect="equal",
            xticks=[-300, -150, 0, 150, 300],
            yticks=[-100, 0, 100],
        )
        flat.tick_params(labelsize=8.5, labelleft=col == 0, pad=2)
        flat.set_xlabel("East (m)", fontsize=9)
        if col == 0:
            flat.set_ylabel("North (m)", fontsize=9)
    save(fig, "flight_top_view" if flight else "planned_xy_views")


if __name__ == "__main__":
    for seed in (4105, 4180):
        render(seed)
