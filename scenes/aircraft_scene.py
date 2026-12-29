from __future__ import annotations
from pathlib import Path
from xml.etree import ElementTree as ET
from .scene_spec import SceneSpec

_DEFAULT_PLANE = Path(__file__).resolve().parents[1] / "model" / "plane.xml"


def compose_aircraft_scene_xml(
    scene: SceneSpec, plane_xml_path: str | Path = _DEFAULT_PLANE
) -> str:
    scene.validate()
    root = ET.parse(plane_xml_path).getroot()
    world = root.find("worldbody")
    if world is None:
        raise ValueError("aircraft MJCF has no worldbody")
    existing = {g.attrib.get("name") for g in world.findall("geom")}
    ground = world.find('./geom[@name="ground"]')
    if ground is None:
        raise ValueError("aircraft MJCF has no ground geom")
    ground.set("size", f"{scene.length_m / 2:g} {scene.width_m / 2:g} 0.1")
    # MJX JAX currently lacks cylinder-box collision. The rotor collision
    # proxy is disabled in the composed planning scene; the fuselage box
    # remains the aircraft-obstacle collision proxy.
    rotor = world.find('.//geom[@name="rotor_puller_collision"]')
    if rotor is not None:
        rotor.set("contype", "0")
        rotor.set("conaffinity", "0")
    for obstacle in scene.obstacles:
        if obstacle.name in existing:
            raise ValueError(f"duplicate geom name: {obstacle.name}")
        size = (
            f"{obstacle.sx_m / 2:g} {obstacle.sz_m / 2:g}"
            if obstacle.kind == "cylinder"
            else f"{obstacle.sx_m / 2:g} {obstacle.sy_m / 2:g} {obstacle.sz_m / 2:g}"
        )
        ET.SubElement(
            world,
            "geom",
            {
                "name": obstacle.name,
                "type": obstacle.kind,
                "pos": f"{obstacle.x_m:g} {obstacle.y_m:g} {obstacle.z_m:g}",
                "size": size,
                "contype": "1",
                "conaffinity": "1",
            },
        )
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"
