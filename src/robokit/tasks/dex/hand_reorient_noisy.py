"""Shadow Hand reorientation with noisy actuation, a reduced actor state, and a time limit between goals."""

from dataclasses import replace

import torch

from robokit.env import Action, Build, Env, Observation, Reset, Reward, Termination
from robokit.tasks.dex.hand_reorient import SHADOW_REORIENT_ASYMMETRIC, Reorientation, build_scene


class NoisyReorientation(Reorientation):
    """Track reset-sampled biases and the time and successes in a series of goals."""

    def __init__(self, env: Env):
        super().__init__(env, tolerance=0.4)
        self.noisy_action = torch.zeros_like(env.action)
        self.action_bias = torch.zeros_like(self.noisy_action)
        self.observation_bias = self.value.new_zeros((env.num_envs, 42))
        self.since_goal = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.successes = torch.zeros_like(self.since_goal)
        self.finished = torch.zeros_like(self.reached)

    def initialize(self, env: Env, mask: torch.Tensor):
        super().initialize(env, mask)
        action_bias = 0.015 * torch.randn_like(self.action_bias).abs()
        observation_bias = 0.0001 * torch.randn_like(self.observation_bias).abs()
        self.action_bias.copy_(torch.where(mask[:, None], action_bias, self.action_bias))
        self.observation_bias.copy_(torch.where(mask[:, None], observation_bias, self.observation_bias))
        self.noisy_action.masked_fill_(mask[:, None], 0.0)
        self.since_goal.masked_fill_(mask, 0)
        self.successes.masked_fill_(mask, 0)
        self.finished.masked_fill_(mask, False)

    def step(self, env: Env):
        super().step(env)
        raw_effort = env.action.square().sum(1)
        actual_effort = self.noisy_action.square().sum(1)
        self.value.sub_(50.0 * self.fallen + 0.0002 * (actual_effort - raw_effort))
        self.since_goal.add_(1).masked_fill_(self.reached, 0)
        self.successes.add_(self.reached)
        self.finished.copy_((self.since_goal >= 160) | (self.successes >= 50))

    def timed_out(self, env: Env) -> torch.Tensor:
        """Whether the current series timed out."""
        return self.finished


def noisy_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Apply command noise and smooth the joint motors' targets before limiting their travel."""
    task = env.component(NoisyReorientation)
    task.noisy_action.copy_(action + 0.05 * torch.randn_like(action) + task.action_bias)
    targets = task.joint_targets(env, task.noisy_action)
    targets[:, :16] = torch.lerp(env.sim.data.torch.ctrl[:, :16], targets[:, :16], 0.30)
    return targets.clamp(*task.ctrl_limits.unbind(1))


def observation(env: Env, critic: bool = False) -> torch.Tensor:
    """Use actual noisy motor commands and add sensor noise for the reduced actor."""
    task = env.component(NoisyReorientation)
    state = task.hand_state(env) if critic else task.reduced_hand_state(env)
    state = torch.cat((state[:, : -len(env.action_names)], task.noisy_action), 1)
    if not critic:
        state = state + 0.002 * torch.randn_like(state) + task.observation_bias
    return state


SHADOW_REORIENT_NOISY = replace(
    SHADOW_REORIENT_ASYMMETRIC,
    dt=0.05,
    scene=Build(build_scene, wrenches=True),
    actions=Action(noisy_targets, device="hand"),
    observations={
        "policy": [Observation(observation)],
        "critic": [
            Observation(observation, pure=True, critic=True),
            Observation(Reorientation.fingertip_wrenches, pure=True),
        ],
    },
    rewards={"goal_score": Reward(Reorientation.reward, weight=20.0)},
    terminations={
        "fell": Termination(Reorientation.failed),
        "finished": Termination(NoisyReorientation.timed_out, time_out=True),
    },
    components={"goal": NoisyReorientation},
    resets={"goal": Reset(NoisyReorientation.initialize)},
)


__all__ = ["SHADOW_REORIENT_NOISY"]
