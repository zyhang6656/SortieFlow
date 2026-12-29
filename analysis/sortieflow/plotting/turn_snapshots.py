"""Figure 5. MuJoCo views at the stored turn and clearance events."""

from .common import *
from .trajectory_views import trail, mj, to_rgb
from scenes.scene_spec import SceneSpec, ObstacleSpec
from scenes.aircraft_scene import compose_aircraft_scene_xml

CASE = EXP / "fixed_4180"


def main():
    task = json.loads(
        (ROOT / "analysis/four_experiments/data/paired_maps/city54/maps/4180.json").read_bytes()
    )
    scene = dict(task["scene"])
    scene["obstacles"] = tuple(ObstacleSpec(**o) for o in scene["obstacles"])
    xml = compose_aircraft_scene_xml(SceneSpec(**scene), ROOT / "model/plane_native_surfaces.xml")
    xml = xml.replace(
        "<asset>",
        '<asset><texture type="skybox" builtin="gradient" rgb1=".76 .84 .90" rgb2=".95 .96 .97" width="256" height="1536"/>',
        1,
    )
    assets = {"meshes/" + p.name: p.read_bytes() for p in (ROOT / "model/meshes").glob("*.obj")}
    model = mj.MjModel.from_xml_string(xml, assets)
    model.vis.global_.offwidth = 900
    model.vis.global_.offheight = 480
    model.vis.map.znear = 0.00001
    model.vis.map.zfar = 20
    model.geom_matid[0] = -1
    model.geom_rgba[0] = [0.87, 0.88, 0.89, 1]
    boxes = [
        (np.array([o.x_m, o.y_m, o.z_m]), np.array([o.sx_m, o.sy_m, o.sz_m]) / 2)
        for o in scene["obstacles"]
    ]
    for o in scene["obstacles"]:
        model.geom_rgba[model.geom(o.name).id] = [0.55, 0.62, 0.68, 1]
    d = mj.MjData(model)
    model.vis.global_.fovy = 66
    model.light_diffuse[:] = [0.28, 0.28, 0.28]
    model.light_specular[:] = 0
    model.geom_rgba[0] = [0.74, 0.78, 0.81, 1]
    model.vis.headlight.ambient[:] = [0.61, 0.62, 0.63]
    model.vis.headlight.diffuse[:] = [0.21, 0.21, 0.21]
    model.vis.headlight.specular[:] = 0
    for g in range(model.ngeom):
        if model.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
            name = model.geom(g).name
            model.geom_matid[g] = -1
            model.geom_rgba[g] = [
                *to_rgb("#F8A62F" if "elevon" in name or "rudder" in name else "#10385B"),
                1,
            ]
    # Preserve the 3:2 camera crop and equal spacing in both directions.
    width, gutter, gap, header = 9.8, 0.28, 0.046, 0.30
    panel = (width - gutter - 3 * gap) / 4
    pitch = panel * 2 / 3 + gap
    height = header + 4 * pitch - gap
    flight = plt.figure(figsize=(width, height))
    names = dict(METHODS, SFC="SFC-SCP", Spline="A-B-spline")
    phases = ("Turn entry", "Banked turn", "Turn exit", "Closest approach")
    metrics = pd.read_csv(CASE / "flight_metrics.csv").replace(DISPLAY_NAMES).set_index("method")
    assert metrics.index.is_unique
    with mj.Renderer(model, 480, 900, max_geom=6000) as renderer:

        def render(pos, az, el, distance, paths):
            camera = mj.MjvCamera()
            camera.lookat[:] = pos
            camera.azimuth, camera.elevation, camera.distance = az, el, distance
            mj.mj_forward(model, d)
            renderer.update_scene(d, camera)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            for args in paths:
                trail(renderer.scene, *args, eye=eye)
            return renderer.render().copy()

        for i, row in enumerate(cases(4180)):
            m = row.method
            c = to_rgb(COLORS[m])
            q = np.load(CASE / f"{m}_flight.npz")["qpos"]
            p = q[:, :3]
            with np.load(ROOT / row.trace_path) as z:
                signed = np.rad2deg(z["roll_rad"])
                bank = np.abs(signed)
            events = pd.read_csv(CASE / "frame_times.csv")
            ticks = np.rint(
                events[events.method.replace({"SAS*+JITEP": "JITEP"}) == m].time_s / 0.004
            ).astype(int)
            assert len(ticks) == 4
            for j, idx in enumerate(ticks):
                d.qpos[:] = q[idx]
                vel = p[min(idx + 1, len(p) - 1)] - p[max(0, idx - 1)]
                # Keep the horizon level so the measured bank angle is visible.
                heading = np.arctan2(vel[1], vel[0])
                forward = np.array([np.cos(heading), np.sin(heading), 0.0])
                eye = p[idx] - 2.55 * forward + [0.0, 0.0, 1.32]
                aim = p[idx] + 5.4 * forward
                delta = aim - eye
                elevation = np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
                split = int(row.execution_goal_tick) * 25
                leg = "outbound" if idx <= split else "inbound"
                first, stop = (0, split + 1) if leg == "outbound" else (split, len(p))
                assert first <= idx < stop
                local = [(p[first : idx + 1], c, 0.049, 10), (p[idx:stop], c, 0.045, 10)]
                route = planned(row)
                gate = np.linalg.norm(route - np.asarray(task["goal_enu"]), axis=1).argmin()
                ahead = route[: gate + 1] if leg == "outbound" else route[gate:]
                arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ahead, axis=0), axis=1))]
                if arc[-1] > 0:
                    for s in np.arange(0.1, arc[-1], 0.97):
                        seg = np.stack(
                            [np.interp([s, min(s + 0.56, arc[-1])], arc, k) for k in ahead.T],
                            axis=1,
                        )
                        local.append((seg, to_rgb("#212121"), 0.053, 1))
                # Keep both directions in the frame until clipped by the camera or a wall.
                frame = render(aim, np.degrees(heading), elevation, np.linalg.norm(delta), local)
                x = gutter + i * (panel + gap)
                y = height - header - j * pitch - panel * 2 / 3
                ax = flight.add_axes([x / width, y / height, panel / width, panel * 2 / 3 / height])
                ax.imshow(frame[:, 90:810])
                ax.set_axis_off()
                center = (x + panel / 2) / width
                if j == 0:
                    flight.text(
                        center,
                        1 - header / (2 * height),
                        names[m],
                        color=COLORS[m],
                        ha="center",
                        va="center",
                        fontsize=12.5,
                        weight="bold",
                    )
                if i == 0:
                    flight.text(
                        (gutter - gap) / (2 * width),
                        (y + panel / 3) / height,
                        phases[j],
                        ha="center",
                        va="center",
                        fontsize=12,
                        rotation=90,
                    )
                if j == 3:
                    # Table 8 uses continuous segment minima; show the nearest saved pose.
                    record = metrics.loc[names[m]]
                    assert abs(record.closest_time_s - idx * 0.004) <= 0.004
                    value = rf"$d_{{\min}} = {record.min_obstacle_margin_m:.3f}$ m"
                else:
                    value = rf"$\phi = {signed[idx]:+.1f}$°"
                ax.text(
                    0.035,
                    0.952,
                    value,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=11.8,
                    color="#10273B",
                    bbox=dict(
                        boxstyle="square,pad=.17", facecolor="white", edgecolor="none", alpha=0.89
                    ),
                )
    save(flight, "flight_mujoco_frames")


if __name__ == "__main__":
    main()
