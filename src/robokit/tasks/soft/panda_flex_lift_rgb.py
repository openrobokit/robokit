"""Camera-policy variants of the Panda deformable lift tasks."""

from dataclasses import replace

from robokit.env import Build, Observation
from robokit.sim import RenderConfig
from robokit.tasks.soft.panda_flex_lift import PANDA_SOFT_BEAM, build_scene, observation


PANDA_SOFT_BEAM_RGB = replace(
    PANDA_SOFT_BEAM,
    num_envs=256,
    cameras={"camera": RenderConfig("table", renderer="mujoco")},  # ovrtx draws no MuJoCo flexes
    observations={**PANDA_SOFT_BEAM.observations, "policy": [Observation(observation, pure=True, vision=True)]},
    reset_kinematics=False,
)
PANDA_CLOTH_RGB = replace(PANDA_SOFT_BEAM_RGB, scene=Build(build_scene, object_shape="cloth"))
PANDA_CABLE_RGB = replace(PANDA_SOFT_BEAM_RGB, scene=Build(build_scene, object_shape="cable"))


__all__ = ["PANDA_CABLE_RGB", "PANDA_CLOTH_RGB", "PANDA_SOFT_BEAM_RGB"]
