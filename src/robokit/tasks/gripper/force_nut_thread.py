"""Seat a held nut with a force-aware absolute pose policy."""

from dataclasses import replace

import torch

from robokit.env import Action, Build, Env, Observation, Reset, Reward, Use
from robokit.tasks.gripper.force_peg_insert import ForceAssemblyDriver, ForceAssemblyTarget
from robokit.tasks.gripper.nut_thread import BOLT_TIP, PANDA_NUT_THREAD, build_scene, reset, threading
from robokit.tasks.gripper.peg_insert import DT, Assembly


def entrance(env: Env) -> torch.Tensor:
    """Return the fixture entrance in world axes."""
    fixture = env.sim.data.torch.mocap_pos[:, env.component(Assembly).socket]
    return fixture + fixture.new_tensor((0, 0, BOLT_TIP))


def seated(env: Env) -> torch.Tensor:
    """Whether the nut has threaded on."""
    return threading(env, success_only=True)


PANDA_FORCE_NUT_THREAD = replace(
    PANDA_NUT_THREAD,
    scene=Build(build_scene, wrist_force=True),
    devices={"arm": ForceAssemblyDriver},
    actions=Action(ForceAssemblyTarget.targets, device="arm", clip=1),
    components={**PANDA_NUT_THREAD.components, "action": Use(ForceAssemblyTarget, entrance=entrance, seated=seated)},
    skip_empty_reset=True,
    observations={
        group: [Observation(ForceAssemblyTarget.observation, critic=group == "critic", pure=True)]
        for group in ("policy", "critic")
    },
    rewards={
        **PANDA_NUT_THREAD.rewards,
        "excess_force": Reward(ForceAssemblyTarget.pressure_excess, weight=-0.05 / DT),
        "prediction_error": Reward(ForceAssemblyTarget.prediction_error, weight=-1 / DT),
        "asset_error": Reward(ForceAssemblyTarget.asset_cost, weight=-0.001 / DT),
        "action_rate": Reward(ForceAssemblyTarget.action_cost, weight=-0.1 / DT),
    },
    resets={"parts": Reset(reset, wrist_start=1.65)},
)
