from pathlib import Path
import xml.etree.ElementTree as ET

XML = Path(__file__).parents[1] / "model" / "plane.xml"


def _find_named(root, tag, name):
    for e in root.iter(tag):
        if e.attrib.get("name") == name:
            return e
    raise AssertionError(f"missing {tag} {name}")


def test_world_and_base_collision_match_reference():
    root = ET.parse(XML).getroot()
    option = root.find("option")
    assert option.attrib["timestep"] == "0.004"
    assert option.attrib["gravity"] == "0 0 -9.8066"
    plane = _find_named(root, "body", "base_link")
    assert plane.attrib["pos"] == "0 0 0.246"
    collision = _find_named(root, "geom", "base_link_collision")
    assert collision.attrib["type"] == "box"
    assert collision.attrib["pos"] == "0 0 -0.07"
    assert collision.attrib["size"] == "0.235 0.235 0.055"


def test_all_reference_links_exist():
    root = ET.parse(XML).getroot()
    names = {b.attrib.get("name") for b in root.iter("body")}
    expected = {
        "base_link",
        "plane/imu_link",
        "airspeed::link",
        "gps::link",
        "rotor_puller",
        "left_elevon",
        "right_elevon",
        "left_flap",
        "right_flap",
        "elevator",
        "rudder",
    }
    assert expected <= names


def test_rotor_hinge_axis_reproduces_sdf_parent_frame_axis_exactly():
    import math
    import numpy as np

    root = ET.parse(XML).getroot()
    joint = _find_named(root, "joint", "rotor_puller_joint")
    axis_local = np.fromstring(joint.attrib["axis"], sep=" ")
    theta = 1.57
    # SDF sets axis=(1,0,0) with use_parent_model_frame=1 while the rotor link
    # itself has R_y(1.57).  MuJoCo's hinge axis is specified in the child body
    # frame, so R_y(theta) @ axis_local must equal parent +X.
    c, s = math.cos(theta), math.sin(theta)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    assert np.allclose(Ry @ axis_local, [1.0, 0.0, 0.0], atol=2e-9)


def test_visual_material_base_colors_match_gazebo_material_script():
    root = ET.parse(XML).getroot()
    mats = {m.attrib["name"]: m for m in root.findall("./asset/material")}
    assert mats["darkgrey"].attrib["rgba"] == "0.175 0.175 0.175 1"
    assert mats["blue"].attrib["rgba"] == "0 0 1 1"
    assert mats["black"].attrib["rgba"] == "0 0 0 1"
