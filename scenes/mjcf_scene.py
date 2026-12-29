from __future__ import annotations
from xml.etree import ElementTree as ET
from .scene_spec import SceneSpec


def scene_to_mjcf(scene: SceneSpec) -> str:
    scene.validate()
    root = ET.Element("mujoco", {"model": "fixedwing_static_scene"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    ET.SubElement(
        root, "option", {"timestep": "0.004", "gravity": "0 0 -9.8066", "integrator": "Euler"}
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "geom",
        {
            "name": "ground",
            "type": "plane",
            "size": f"{scene.length_m / 2:g} {scene.width_m / 2:g} 0.1",
            "contype": "1",
            "conaffinity": "1",
        },
    )
    for obstacle in scene.obstacles:
        size = (
            f"{obstacle.sx_m / 2:g} {obstacle.sz_m / 2:g}"
            if obstacle.kind == "cylinder"
            else f"{obstacle.sx_m / 2:g} {obstacle.sy_m / 2:g} {obstacle.sz_m / 2:g}"
        )
        attrs = {
            "name": obstacle.name,
            "type": obstacle.kind,
            "pos": f"{obstacle.x_m:g} {obstacle.y_m:g} {obstacle.z_m:g}",
            "size": size,
            "contype": "1",
            "conaffinity": "1",
        }
        ET.SubElement(world, "geom", attrs)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"
