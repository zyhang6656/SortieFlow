from __future__ import annotations
from dataclasses import dataclass
import mujoco
from mujoco import mjx
from .scene_spec import SceneSpec
from .mjcf_scene import scene_to_mjcf


@dataclass(frozen=True)
class LoadedMJXScene:
    mj_model: mujoco.MjModel
    mjx_model: object
    mjx_data: object
    xml: str


def load_mjx_scene(scene: SceneSpec) -> LoadedMJXScene:
    xml = scene_to_mjcf(scene)
    mj_model = mujoco.MjModel.from_xml_string(xml)
    mjx_model = mjx.put_model(mj_model, impl="jax")
    mjx_data = mjx.make_data(mjx_model, impl="jax")
    return LoadedMJXScene(mj_model, mjx_model, mjx_data, xml)
