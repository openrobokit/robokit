"""Track an episode-long body velocity command with the authored ANYmal C."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Env, Observation, Reset, Reward, Termination
from robokit.sim import Sim, SimDriver
from robokit.tasks.locomotion.anymal_velocity import (
    ANYMAL_C_ROUGH_VELOCITY,
    ANYMAL_C_VELOCITY,
    build_scene,
    thigh_contacts,
)
from robokit.tasks.locomotion.velocity import FootAirTime, HeightScan, Terrain, VelocityCommand


class EpisodeCommand(VelocityCommand):
    """Hold a sampled planar twist and assigned terrain tile until reset."""

    def __init__(self, env: Env, terrain: Terrain):
        self.env = env
        self.command = torch.zeros((env.num_envs, 3), device=env.device)
        names = env.sim.entity("robot").joint_names
        order = [names.index(name.removeprefix("robot/")) for name in env.action_names]
        self.joints = torch.as_tensor(order, device=env.device)
        tiles = terrain.origins
        level = torch.randint(tiles.shape[0], (env.num_envs,), device=env.device)
        column = torch.arange(env.num_envs, device=env.device) % tiles.shape[1]
        self.origin = tiles[level, column]

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset selected worlds and draw their fixed episode commands."""
        mdp.reset_base(env, mask, origin=self.origin)
        mdp.reset_joints(env, mask, ctrl=True)
        self.command.copy_(torch.where(mask[:, None], 2 * torch.rand_like(self.command) - 1, self.command))

    def reset(self, mask: torch.Tensor):
        steps = self.env.steps
        steps.copy_(torch.where(mask.all(), torch.randint_like(steps, high=1000), steps))


def _joint_driver(sim: Sim) -> SimDriver:
    """Name each actuator in HAA, HFE and KFE order across all four legs."""
    names = tuple(f"robot/{leg}_{joint}" for joint in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH"))
    return SimDriver(sim, names)


def ordered_joint_state(env: Env, velocity: bool = False) -> torch.Tensor:
    """Read relative joint positions or velocities in the actuator command order."""
    state = mdp.joint_vel(env) if velocity else mdp.joint_pos(env)
    return state[:, env.component(EpisodeCommand).joints]


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Send each half-radian residual to the named actuator."""
    home = env.sim.entity("robot").data.default_joint_pos[env.component(EpisodeCommand).joints]
    return home + 0.5 * action


_ANYMAL_FLAT_POLICY = [
    *ANYMAL_C_VELOCITY.observations["critic"][:4],
    Observation(ordered_joint_state, pure=True),
    Observation(ordered_joint_state, pure=True, velocity=True),
    Observation(mdp.last_action, pure=True),
]
_ANYMAL_ROUGH_POLICY = [
    *_ANYMAL_FLAT_POLICY[:6],
    ANYMAL_C_ROUGH_VELOCITY.observations["critic"][-1],
    _ANYMAL_FLAT_POLICY[-1],
]

ANYMAL_C_EPISODE_VELOCITY = replace(
    ANYMAL_C_VELOCITY,
    scene=Build(build_scene, timestep=0.005),
    devices={"robot": _joint_driver},
    actions=Action(joint_targets, device="robot"),
    observations={"policy": _ANYMAL_FLAT_POLICY, "critic": _ANYMAL_FLAT_POLICY},
    rewards={
        **ANYMAL_C_VELOCITY.rewards,
        "swing_air_time": Reward(FootAirTime.score, weight=0.5),
        "thigh_contacts": Reward(thigh_contacts, weight=-1.0, stride=1),
    },
    terminations={
        "base_contact": Termination(thigh_contacts, sensor="body_contact", stride=1),
        "timeout": Termination.after_steps(999),
    },
    resets={"command": Reset(EpisodeCommand.sample)},
    components={"terrain": Terrain, "command": EpisodeCommand, "swing_air_time": FootAirTime},
    events={},
)

ANYMAL_C_ROUGH_EPISODE_VELOCITY = replace(
    ANYMAL_C_EPISODE_VELOCITY,
    scene=Build(build_scene, rough=True, timestep=0.005),
    observations={"policy": _ANYMAL_ROUGH_POLICY, "critic": _ANYMAL_ROUGH_POLICY},
    rewards={
        **ANYMAL_C_EPISODE_VELOCITY.rewards,
        "flat_orientation": ANYMAL_C_ROUGH_VELOCITY.rewards["flat_orientation"],
    },
    components={**ANYMAL_C_EPISODE_VELOCITY.components, "scan": HeightScan},
)
