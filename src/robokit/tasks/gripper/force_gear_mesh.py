"""Seat the medium gear with absolute pose control and wrist force feedback."""

from dataclasses import replace

import torch

from robokit.env import Action, Env, Observation, Reset, Reward, Scene, Use
from robokit.tasks.gripper import nist_assembly
from robokit.tasks.gripper.force_peg_insert import ForceAssemblyDriver, ForceAssemblyTarget
from robokit.tasks.gripper.nist_assembly import NIST_GEAR_MESH, Bank
from robokit.tasks.gripper.peg_insert import Assembly
from robokit.tasks.gripper.reach import PoseTarget


def entrance(env: Env) -> torch.Tensor:
    """Return the top of the middle post in world axes."""
    return env.sim.data.torch.site_xpos[:, env.sim.mjm.site("gear_entrance").id]


def seated(env: Env) -> torch.Tensor:
    """Whether both native gear keypoints are within one millimeter of the goal."""
    return env.component(Bank).distance(env) < 0.001


class ForceGearBank(Bank):
    """Use the bank's reset states and assess seating directly from the fixture geometry."""

    def step(self, env: Env):
        self.succeeded.copy_(seated(env))


def build_scene() -> Scene:
    """The NIST gear scene with the wrist sensor and the medium gear's goal frame, site `gear_entrance`."""
    return nist_assembly.build_scene(gear=True, wrist_force=True)


def mesh_reward(env: Env) -> torch.Tensor:
    """Reward approaching and seating both keypoints on the middle post."""
    distance = env.component(Bank).distance(env)
    shape = (2 * (5 * distance).cosh() + 4).reciprocal()
    shape += (2 * (50 * distance).cosh() + 2).reciprocal() + (2 * (100 * distance).cosh()).reciprocal()
    return shape + (distance < 0.018) + (distance < 0.001)


NIST_FORCE_GEAR_MESH = replace(
    NIST_GEAR_MESH,
    scene=build_scene,
    devices={"arm": ForceAssemblyDriver},
    actions=Action(ForceAssemblyTarget.targets, device="arm", clip=1),
    components={  # the whole model is the arm, its hand body `hand`
        "assembly": Use(Assembly, part="part", socket="fixture", entity="", tip="hand"),
        "ik": Use(PoseTarget, entity="", tip="hand"),
        "action": Use(ForceAssemblyTarget, entrance=entrance, seated=seated, grip=-0.01),
        "bank": Use(ForceGearBank, reset_family=4),
    },
    skip_empty_reset=True,
    observations={
        group: [Observation(ForceAssemblyTarget.observation, critic=group == "critic", pure=True)]
        for group in ("policy", "critic")
    },
    rewards={
        "mesh": Reward(mesh_reward, weight=1 / NIST_GEAR_MESH.dt),
        "excess_force": Reward(ForceAssemblyTarget.pressure_excess, weight=-0.05 / NIST_GEAR_MESH.dt),
        "prediction_error": Reward(ForceAssemblyTarget.prediction_error, weight=-1 / NIST_GEAR_MESH.dt),
        "asset_error": Reward(ForceAssemblyTarget.asset_cost, weight=-0.001 / NIST_GEAR_MESH.dt),
        "action_rate": Reward(ForceAssemblyTarget.action_cost, weight=-0.1 / NIST_GEAR_MESH.dt),
    },
    terminations={"timeout": NIST_GEAR_MESH.terminations["timeout"]},
    resets={"bank": Reset(Bank.sample)},
    curriculum=None,
)
