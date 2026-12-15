"""G1 AMASS: a Unitree G1 sprints in physics, tracking an AMASS clip retargeted to it; `G1_AMASS` is its config."""

import functools
from typing import Dict

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.assets import fetch
from robokit.costs import StateCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import SimDriver


REPO, REVISION = "retarget/retarget_example", "8b0cdf2b24cc86d1c859050c5b0317ddbec59a63"  # G1 scene and clips
CLIP = "processed/amass/unitree_g1/humanoid/sprint"  # 64 frames, 33.5 ms apart: pelvis pose and 29 joints
FILES = [f"{CLIP}/0/trajectory_kinematic.npz", f"{CLIP}/scene.xml", "processed/amass/assets/robots/unitree_g1/**"]


@functools.cache
def _load_clip() -> Dict[str, np.ndarray]:
    """The clip's `qpos` and `qvel`, and `qpos_ref`: its `qpos` upsampled 2x to the 60 Hz sim step."""
    clip = dict(np.load(fetch(FILES, REVISION, REPO) / CLIP / "0/trajectory_kinematic.npz"))
    n = len(clip["qpos"])
    clip["qpos_ref"] = np.stack([np.interp(np.linspace(0, n - 1, 2 * n), np.arange(n), c) for c in clip["qpos"].T], 1)
    return clip


def build_spec() -> mujoco.MjSpec:
    """The clip's G1 scene, where only the feet touch the floor, at the 60 Hz step."""
    path = fetch(FILES, REVISION, REPO) / CLIP / "scene.xml"
    scene = mujoco.MjSpec.from_file(str(path))
    scene.meshdir = str(path.parent / scene.meshdir)  # absolute, so the viewer's copy finds the meshes
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = 1 / 60, 5, 10
    scene.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return scene


def build_scene() -> Scene:
    """The G1 at the clip's first frame and velocity."""
    clip = _load_clip()
    qpos_ref = clip["qpos_ref"]
    state = {"qpos": qpos_ref[0], "qvel": clip["qvel"][0], "ctrl": qpos_ref[0, 7:]}
    return Scene(build_spec().compile(), data=state, nconmax=120, njmax=500)


class Reference(Component):
    """The clip, its joints as the actuators' reference, and the cost of tracking it."""

    def __init__(self, env: Env):
        self.clip = _load_clip()
        """The clip's `qpos` and `qvel`, and `qpos_ref`: its `qpos` upsampled 2x to the 60 Hz sim step."""
        qpos_ref, nv = self.clip["qpos_ref"], env.sim.mjm.nv
        self.ctrl_ref = qpos_ref[:, 7:]
        """The clip's joints `(T, 29)`, the actuators' reference (`mdp.ReferenceTarget`)."""
        self.state = StateCost(qpos_ref, np.zeros((len(qpos_ref), nv)), np.r_[3.0, 3.0, 3.0, np.ones(nv - 3)])
        """The pelvis's (position 3x) and joints' tracking cost (`mdp.CostReward`)."""


G1_AMASS = EnvConfig(
    num_envs=1,
    dt=1 / 60,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="robot"),  # offsets from the clip's joints
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={
        "reference": Reference,
        "action": Use(mdp.ReferenceTarget, ref="reference.ctrl_ref"),
        "state": Use(mdp.CostReward, term="reference.state"),
    },
    rewards={"state": Reward(mdp.CostReward.cost, weight=-1.0)},
)
