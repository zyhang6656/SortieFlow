from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import mujoco
from mujoco import mjx
from .scene_spec import SceneSpec
from .mjcf_scene import scene_to_mjcf
from .aircraft_scene import compose_aircraft_scene_xml


@dataclass(frozen=True)
class LoadedAircraftMJXScene:
    mj_model: mujoco.MjModel
    mjx_model: object
    mjx_data: object
    xml: str


def _mesh_assets(plane_xml_path: Path) -> dict[str, bytes]:
    mesh_dir = plane_xml_path.parent / "meshes"
    return {f"meshes/{path.name}": path.read_bytes() for path in mesh_dir.glob("*.obj")}


def load_aircraft_mjx_scene(
    scene: SceneSpec, plane_xml_path: str | Path | None = None
) -> LoadedAircraftMJXScene:
    path = (
        Path(plane_xml_path)
        if plane_xml_path
        else Path(__file__).resolve().parents[1] / "model" / "plane.xml"
    )
    xml = compose_aircraft_scene_xml(scene, path)
    mj_model = mujoco.MjModel.from_xml_string(xml, _mesh_assets(path))
    mjx_model = mjx.put_model(mj_model, impl="jax")
    mjx_data = mjx.make_data(mjx_model, impl="jax")
    return LoadedAircraftMJXScene(mj_model, mjx_model, mjx_data, xml)
