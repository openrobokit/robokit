"""A Unitree G1 (or H1, T1) tracks one clip in physics on `G1_LAFAN1`'s scene for SimMPC: `G1_MIMIC`."""

import functools
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from robokit import mdp
from robokit.assets.datasets import lafan1
from robokit.costs import StateCost
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import SimDriver
from robokit.tasks.locomotion import g1_lafan1
from robokit.xform.utils import matrix_to_quaternion, matvec3


CLIP = ""  # the clip's CSV (30 fps, SuperMimic's columns); empty: LAFAN1's `dance1_subject1`


@functools.cache
def load_clip(clip: str = CLIP, robot: str = "g1") -> Dict[str, np.ndarray]:
    """The clip at the 50 Hz control step, as `g1_lafan1.Task` reads it: `qpos` `(T, 7 + J)`, `qvel`, `q`."""
    path = Path(clip) if clip else lafan1.g1_dir() / "g1/dance1_subject1.csv"
    files = sorted(path.parent.glob("*.csv"))
    task = g1_lafan1.Task(torch.device("cpu"), str(path.parent), g1_lafan1.build_model(robot))
    frames = task.clip_id == files.index(path)
    p, R, v, w, q, qd = (x[frames] for x in (task.root_p, task.root_R, task.root_v, task.root_w, task.q, task.qd))
    qpos = torch.cat((p, matrix_to_quaternion(R), q), -1)
    qvel = torch.cat((v, matvec3(R.mT, w), qd), -1)
    return {"qpos": qpos.double().numpy(), "qvel": qvel.double().numpy(), "q": q.double().numpy()}


def build_scene(clip: str = CLIP, robot: str = "g1") -> Scene:
    """`G1_LAFAN1`'s robot at the clip's first frame and velocity, its friction as SuperMimic evaluates it (1.0)."""
    ref = load_clip(clip, robot)
    scene = g1_lafan1.build_scene(robot=robot)
    scene.model.geom_friction[g1_lafan1.robot_meta(scene.model)["robot_geom_ids"], 0] = 1.0
    return Scene(
        scene.model, **scene.options, data={"qpos": ref["qpos"][0], "qvel": ref["qvel"][0], "ctrl": ref["q"][0]}
    )


class Reference(Component):
    """The clip: the actuators' reference (its joints) and the cost of tracking it.

    Args:
        clip: The clip's CSV, as `build_scene`'s.
        robot: The robot, as `build_scene`'s.
    """

    def __init__(self, env: Env, clip: str = CLIP, robot: str = "g1"):
        ref = load_clip(clip, robot)
        self.qpos_ref = ref["qpos"]
        """The clip's `qpos` `(T, 7 + J)` at the control step."""
        self.ctrl_ref = ref["q"]
        """The actuators' reference `(T, J)` (`mdp.ReferenceTarget`)."""
        nv = env.sim.mjm.nv
        self.state = StateCost(self.qpos_ref, np.zeros((len(self.qpos_ref), nv)), np.r_[3.0, 3.0, 3.0, np.ones(nv - 3)])
        """The pelvis's (position 3x) and joints' tracking cost (`mdp.CostReward`)."""


G1_MIMIC = EnvConfig(
    num_envs=1,
    dt=g1_lafan1.K.control_dt,
    scene=Build(build_scene, clip=CLIP),
    devices={"robot": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="robot"),  # offsets from the reference's joints
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={
        "reference": Use(Reference, clip=CLIP),
        "action": Use(mdp.ReferenceTarget, ref="reference.ctrl_ref"),
        "state": Use(mdp.CostReward, term="reference.state"),
    },
    rewards={"state": Reward(mdp.CostReward.cost, weight=-1.0)},
)


__all__ = ["G1_MIMIC", "Reference", "build_scene", "load_clip"]
