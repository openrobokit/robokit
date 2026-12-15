"""Rewards: fn(env) -> `(num_envs,)`."""

import copy
from typing import Any, Optional, Sequence

import torch
import warp as wp

from robokit.env import Component, Env


def gaussian(distance: torch.Tensor, margin: float) -> torch.Tensor:
    """Score a distance with a Gaussian that falls to 0.1 at the margin."""
    return 0.1 ** ((distance / margin).square())


def near(error: torch.Tensor, tolerance: float, margin: float) -> torch.Tensor:
    """1 for an error within `tolerance`, falling linearly to 0.1 a `margin` past it, then to 0."""
    return (1 - 0.9 * (error - tolerance).clamp(min=0.0) / margin).clamp(min=0.0)


class CostReward(Component):
    """The cost of a `robokit.costs` term per world, at each world's step since its reset.

    Args:
        term: The term, or `"<component>.<attribute>"`: the one an earlier component in `components` holds.
        terminal: `SimMPC`'s scale of the horizon's last step; None: its `terminal_scale` x the running scale.
    """

    def __init__(self, env: Env, term: Any, terminal: Optional[float] = None):
        if isinstance(term, str):
            name, attribute = term.split(".")
            term = getattr(env.component(Component, name), attribute)
        self.template, self.term, self.world_steps, self.terminal = term, None, None, terminal
        self.out = wp.zeros(env.num_envs, dtype=float, device=wp.device_from_torch(env.device))

    def resolve(self, env: Env, clock: Optional[wp.array] = None, worlds: int = 1):
        """Bind a copy of the term to `env`'s sim, and to a planner's clock; without one, each world is an instance.

        Args:
            env: The env whose sim the term reads.
            clock: A planner's `[t0, t, horizon]`; None: each world's own step since its reset.
            worlds: Consecutive worlds per instance.
        """
        from robokit.costs.simulation import SimContext
        from robokit.costs.simulation.sim_context import sim_context

        context = sim_context(env.sim)  # pyright: ignore[reportArgumentType]
        context.update({SimContext.WORLDS_PER_INSTANCE: worlds, SimContext.NUM_INSTANCES: env.num_envs // worlds})
        if clock is None:
            clock = wp.zeros(3, dtype=int, device=self.out.device)
            self.world_steps = context[SimContext.WORLD_STEPS] = wp.zeros(
                env.num_envs, dtype=wp.vec2i, device=clock.device
            )
            steps = wp.to_torch(self.world_steps)  # each world: itself, and the step it just took
            steps[:, 0] = torch.arange(env.num_envs, device=env.device)
            self._step_column = steps[:, 1]
        context[SimContext.CLOCK] = clock
        self.term = copy.copy(self.template)
        self.term.resolve(None, context)

    def cost(self, env: Env) -> torch.Tensor:
        """The term's weighted cost `(num_envs,)`: `Reward(mdp.CostReward.cost, weight=-1.0)`."""
        if self.term is None:
            self.resolve(env)
        if self.world_steps is not None:
            self._step_column.copy_(env.steps - 1)
        self.out.zero_()
        self.term.compute_weighted_cost(None, out_cost=self.out)
        return wp.to_torch(self.out)


def action_rate_l2(env: Env) -> torch.Tensor:
    """The squared change of the action since the step before."""
    return ((env.action - env.last_action) ** 2).sum(1)


class ActionRate(Component):
    """The action's squared change and its squared second difference, both summed."""

    def __init__(self, env: Env):
        self.last, self.before_last = torch.zeros_like(env.action), torch.zeros_like(env.action)

    @torch.compile
    def penalty(self, env: Env) -> torch.Tensor:
        """The penalty `(num_envs,)`: `Reward(mdp.ActionRate.penalty, weight=...)`."""
        accel = env.action - 2 * env.last_action + self.before_last
        return ((env.action - env.last_action) ** 2).sum(1) + (accel**2).sum(1)

    def step(self, env: Env):
        self.before_last.copy_(self.last)  # in place, as all state: CUDA graphs may replay the step
        self.last.copy_(env.last_action)

    def reset(self, mask: torch.Tensor):
        self.last.masked_fill_(mask[:, None], 0.0)


@torch.compile
def joint_pos_limits(env: Env, entity: str = "robot", soft: float = 1.0) -> torch.Tensor:
    """How far the joints of entity `entity` are past their soft limits, `soft` of each range (rad), summed."""
    data = env.sim.entity(entity, soft).data
    low, high = data.soft_joint_pos_limits.T
    return ((low - data.joint_pos).clamp(min=0.0) + (data.joint_pos - high).clamp(min=0.0)).sum(1)


@torch.compile
def joint_vel_limits(env: Env, limit: float, entity: str = "robot") -> torch.Tensor:
    """The squared joint speeds over `limit` rad/s, summed."""
    return ((env.sim.entity(entity).data.joint_vel.abs() - limit).clamp(min=0.0) ** 2).sum(1)


@torch.compile
def joint_acc_l2(env: Env, entity: str = "robot") -> torch.Tensor:
    """The squared joint accelerations, summed."""
    return (env.sim.data.torch.qacc[:, env.sim.entity(entity).data.joint_v_adr] ** 2).sum(1)


@torch.compile
def joint_deviation(env: Env, entity: str = "robot", joints: Optional[Sequence[int]] = None) -> torch.Tensor:
    """The squared joint errors from home, summed over `joints` (None: all)."""
    data = env.sim.entity(entity).data
    error = data.joint_pos - data.default_joint_pos
    return ((error if joints is None else error[:, list(joints)]) ** 2).sum(1)


def energy(env: Env, entity: str = "robot") -> torch.Tensor:
    """The mechanical power (W)."""
    data = env.sim.entity(entity).data
    return (data.qfrc_actuator * data.joint_vel).abs().sum(1)


def body_ang_vel_xy(env: Env, body: str, entity: str = "robot") -> torch.Tensor:
    """Body `body`'s (of the entity's `body_names`) squared roll and pitch rates."""
    robot = env.sim.entity(entity)
    return (robot.data.body_link_ang_vel_w[:, robot.find_bodies([body])[0], :2] ** 2).sum(1)


def contact(env: Env, sensor: str, none: bool = False) -> torch.Tensor:
    """Whether contact sensor `sensor` found a contact (`none`: found none)."""
    found = (env.sim.contact(sensor).data.found > 0).any(1)
    return ~found if none else found


@torch.compile
def contact_force(env: Env, sensor: str, force: float = 10.0) -> torch.Tensor:
    """The step's substeps in which contact sensor `sensor` pressed with over `force` N."""
    return (env.sim.contact(sensor).data.force_history.norm(dim=-1) > force).any(-1).sum(0).float()
