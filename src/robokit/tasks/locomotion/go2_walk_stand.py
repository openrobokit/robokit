"""Learn walking and standing with a single Unitree Go2 policy."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Env, Reward
from robokit.tasks.locomotion.velocity import GO2_VELOCITY, Command, planar_base_cost


class WalkStandCommand(Command):
    """The first half of the worlds walk and the rest receive zero commands."""

    def __init__(self, env: Env):
        super().__init__(env)
        self.stand_task = torch.arange(env.num_envs, device=env.device) >= (env.num_envs + 1) // 2

    def reset(self, mask: torch.Tensor):
        super().reset(mask)
        self.standing.logical_or_(self.stand_task)
        self.command.masked_fill_(self.stand_task[:, None], 0.0)


def standing_cost(env: Env, posture: bool = False) -> torch.Tensor:
    """Penalize tilting or changing the neutral posture in the standing worlds."""
    cost = mdp.joint_pos(env).abs().sum(1) if posture else planar_base_cost(env, "horizontal_gravity")
    return cost * env.component(WalkStandCommand).stand_task


GO2_WALK_STAND = replace(
    GO2_VELOCITY,
    components={**GO2_VELOCITY.components, "command": WalkStandCommand},
    rewards={
        **GO2_VELOCITY.rewards,
        "standing_orientation": Reward(standing_cost, weight=-2.5),
        "standing_posture": Reward(standing_cost, weight=-0.5, posture=True),
    },
)
