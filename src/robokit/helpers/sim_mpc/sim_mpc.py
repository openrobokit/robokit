# pyright: reportGeneralTypeIssues=false
# pyright: reportArgumentType=false
# pyright: reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportCallIssue=false
# pyright: reportOperatorIssue=false
"""Plan with receding-horizon MPPI, scoring each sampled plan by a rollout in a copy of the env's task."""

import re
from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import warp as wp

from robokit.env import Env, EnvConfig, Policy
from robokit.helpers.sim_mpc.config import SimMPCConfig
from robokit.opt.sampler import GaussianSampler
from robokit.opt.var_values import VarValues, VectorVar


if TYPE_CHECKING:
    import torch


class _Key(Enum):
    NODES = 0


# --- kernels ----------------------------------------------------------------
@wp.kernel
def _compute_action_kernel(
    nodes: wp.array2d(dtype=wp.float32),
    interpolation: wp.array2d(dtype=float),
    clock: wp.array(dtype=int),
    action: wp.array3d(dtype=float),
):
    """Write each world's actions at steps `clock[1] + k` into `action[k]`: its nodes, interpolated."""
    world, k, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    step = clock[1] + k
    n = action.shape[2]
    value = float(0.0)
    for node in range(interpolation.shape[1]):
        value += interpolation[step, node] * nodes[world, node * n + i]
    action[k, world, i] = value


@wp.kernel
def _set_clock_kernel(
    steps: wp.array(dtype=wp.int64),
    horizon: int,
    ctrl_steps: int,
    clock: wp.array(dtype=int),
    epoch: wp.array(dtype=int),
):
    """The plan's clock `[t0, 0, horizon]`, t0 the first world's step, and the sampler's epoch: no host read."""
    clock[0] = int(steps[0])
    clock[1] = 0
    clock[2] = horizon
    epoch[0] = clock[0] // ctrl_steps


@wp.kernel
def _tick_steps_kernel(steps: wp.array(dtype=wp.int64)):
    steps[wp.tid()] += wp.int64(1)


@wp.kernel
def _set_node_bounds_kernel(
    ctrl_ref: wp.array3d(dtype=float),
    clock: wp.array(dtype=int),
    node_steps: int,
    bounds: wp.array2d(dtype=float),
    lower: wp.array2d(dtype=wp.float32),
    upper: wp.array2d(dtype=wp.float32),
):
    """Each node's command bounds as offsets from its reference at the node's step; the sampler clamps draws to them."""
    instance, column = wp.tid()  # pyright: ignore[reportAssignmentType]
    command = column % bounds.shape[0]
    step = wp.min(clock[0] + column // bounds.shape[0] * node_steps, ctrl_ref.shape[1] - 1)
    reference = ctrl_ref[instance * ctrl_ref.shape[0] // lower.shape[0], step, command]  # a shared one: row 0
    lower[instance, column] = wp.float32(bounds[command, 0] - reference)
    upper[instance, column] = wp.float32(bounds[command, 1] - reference)


@wp.kernel
def _compute_step_cost_kernel(
    term_cost: wp.array2d(dtype=float),
    scales: wp.array2d(dtype=float),
    clock: wp.array(dtype=int),
    cost: wp.array(dtype=float),
):
    """Add every term's step cost at its running scale; thread 0 ticks the clock, which no thread here reads."""
    world = wp.tid()
    for term in range(term_cost.shape[0]):
        cost[world] += scales[term, 0] * term_cost[term, world]
    if world == 0:
        clock[1] = clock[1] + 1


@wp.kernel
def _compute_draw_cost_kernel(
    term_cost: wp.array2d(dtype=float),
    scales: wp.array2d(dtype=float),
    horizon: int,
    num_samples: int,
    temperature: float,
    iteration: int,
    cost: wp.array(dtype=float),
    temperatures: wp.array(dtype=wp.float32),
    costs: wp.array3d(dtype=float),
):
    """Per instance: finish each draw's mean step cost, record the plan's and cheapest draw's, set the temperature."""
    instance = wp.tid()
    start = instance * num_samples
    best, total, count = float(1.0e6), float(0.0), float(0.0)
    for draw in range(start, start + num_samples):
        value = cost[draw]
        for term in range(term_cost.shape[0]):
            value += (scales[term, 1] - scales[term, 0]) * term_cost[term, draw]
        value = value / float(horizon)
        if not wp.isfinite(value) or value > 1.0e6:  # a diverged rollout, left out of the spread
            value = 1.0e6
        cost[draw] = value
        best = wp.min(best, value)
        if value < 1.0e6:
            total += value
            count += 1.0
    mean, squares = total / wp.max(count, 1.0), float(0.0)
    for draw in range(start, start + num_samples):
        if cost[draw] < 1.0e6:
            squares += (cost[draw] - mean) * (cost[draw] - mean)
    temperatures[instance] = temperature * wp.sqrt(squares / wp.max(count, 1.0)) + 1.0e-9
    costs[iteration, instance, 0] = cost[start]
    costs[iteration, instance, 1] = best


@wp.kernel
def _compute_shifted_nodes_kernel(
    nodes: wp.array2d(dtype=wp.float32), shift: wp.array2d(dtype=float), shifted: wp.array2d(dtype=wp.float32)
):
    """Each plan's nodes `ctrl_steps` later: per command, node `j` becomes `sum_k shift[j, k] * node_k`."""
    instance, column = wp.tid()  # pyright: ignore[reportAssignmentType]
    nu = nodes.shape[1] // shift.shape[0]
    node = column // nu
    command = column % nu
    value = float(0.0)
    for k in range(shift.shape[1]):
        value += shift[node, k] * nodes[instance, k * nu + command]
    shifted[instance, column] = value


@wp.kernel
def _set_carried_std_kernel(
    std: wp.array2d(dtype=wp.float32),
    node_std: wp.array2d(dtype=wp.float32),
    low: float,
    high: float,
    std_reset: wp.array2d(dtype=wp.float32),
):
    """Per world: the next plan's noise, the configured one at this plan's refit scale (RMS of drawn nodes), clipped."""
    instance = wp.tid()
    total, count = float(0.0), float(0.0)
    for j in range(std.shape[1]):
        if node_std[instance, j] > 0.0:
            ratio = float(std[instance, j]) / float(node_std[instance, j])
            total += ratio * ratio
            count += 1.0
    scale = wp.clamp(wp.sqrt(total / wp.max(count, 1.0)), low, high)
    for j in range(std.shape[1]):
        std_reset[instance, j] = wp.float32(scale * float(node_std[instance, j]))


# --- planner ----------------------------------------------------------------
class SimMPC(Policy):
    """Receding-horizon MPPI for every world of an `Env`, each planned by `config.num_samples` simulated rollouts.

    Lifecycle:
        1. `__init__` builds the rollouts on `num_envs * num_samples` worlds: no events, observations or terminations.
        2. The first `get_action` captures their graphs: one per step with `mdp.CostReward`s and `mdp.ReferenceTarget`.
        3. `get_action` runs them from the env's state (`Env.get_state`) and returns the next `ctrl_steps` actions.
        4. The caller steps the env through them, then plans again; `reset` starts a new episode's plans.
        `run` does 3 and 4 from a reset for a number of steps.

    Args:
        config: The settings: node noise (`ctrl_std`), horizon and sampling budget.
        env: The env planned for, one instance per world; each task reward costs -weight x value per step.
        task: The task the rollouts run instead of `env`'s, such as one with a cheaper model; its state must match.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp,module:torch)
        >>> import mujoco
        >>> from robokit import mdp
        >>> from robokit.env import Action, Env, EnvConfig, Reward, Scene, Use
        >>> from robokit.sim import SimDriver
        >>> from robokit.costs import SensorCost
        >>> xml = (
        ...     '<mujoco><option timestep="0.01"/><worldbody><body><joint name="x" type="slide" damping="5"/>'
        ...     '<geom size="0.05" mass="1"/></body></worldbody><actuator><position joint="x" kp="50"/></actuator>'
        ...     '<sensor><jointpos name="x" joint="x"/></sensor></mujoco>'
        ... )
        >>> task = EnvConfig(
        ...     num_envs=1,
        ...     dt=0.01,
        ...     scene=Scene(mujoco.MjModel.from_xml_string(xml)),  # a cart to drive to x = 0.3
        ...     devices={"cart": SimDriver},
        ...     observations={},
        ...     components={
        ...         "action": mdp.ReferenceTarget,
        ...         "x": Use(mdp.CostReward, term=SensorCost(np.full((1, 1), 0.3), {"x": 100.0})),
        ...     },
        ...     actions=Action(mdp.ReferenceTarget.targets, device="cart"),
        ...     rewards={"x": Reward(mdp.CostReward.cost, -1.0)},
        ... )
        >>> env = Env(task)
        >>> mpc = SimMPC(SimMPCConfig(num_samples=32, horizon_steps=20, node_steps=10, ctrl_steps=10), env)
        >>> obs, info = env.reset()
        >>> for _ in range(6):
        ...     for action in mpc.get_action(obs):  # (ctrl_steps, worlds, actions)
        ...         obs, reward, terminated, truncated, info = env.step(action)
        >>> round(float(env.sim.data.torch.qpos[0, 0]), 1), mpc.costs.shape  # each iteration's plan and best costs
        (0.3, (4, 1, 2))
        >>> qpos = mpc.run(60)  # the same from a reset: the states before and after each step
        >>> round(float(qpos[0, -1, 0]), 1), tuple(qpos.shape)
        (0.3, (1, 61, 1))
    """

    def __init__(self, config: SimMPCConfig, env: Env, task: Optional[EnvConfig] = None):

        from robokit import mdp
        from robokit.sim import MotorDriver, SimDriver

        batch_size, worlds = env.num_envs, config.num_samples
        self.config, self.env, self.batch_size = config, env, batch_size
        self.device = wp.device_from_torch(env.device)
        if config.num_samples < 2:
            raise ValueError("num_samples needs two draws")
        task = env.config if task is None else task
        rollout = replace(task, num_envs=batch_size * worlds, events={}, observations={}, terminations={})
        with wp.ScopedDevice(self.device):
            self.model = Env(rollout)
            """The rollout env: each world's `num_samples` worlds in a row."""
        n = self.n = len(env.action_names)
        # --- interpolation: every mode is linear in the nodes, so one row of node weights per step ---
        num_nodes = -(-config.horizon_steps // config.node_steps) + 1
        self.num_nodes = num_nodes
        steps = np.arange(config.ctrl_steps + (num_nodes - 1) * config.node_steps + 1)  # past the last shifted node
        basis = config.interpolation
        if isinstance(basis, str):
            node = np.minimum(steps // config.node_steps, num_nodes - 1)  # each step's segment start
            phase = np.minimum(steps / config.node_steps - node, 1.0)  # and how far into the segment it is
            powers = {  # weights of nodes `node - 1 .. node + 2` per power of `phase`, clamped to the ends
                "linear": [[0, 1, 0, 0], [0, -1, 1, 0]],
                "cubic": [[0, 1, 0, 0], [-0.5, 0, 0.5, 0], [1, -2.5, 2, -0.5], [-0.5, 1.5, -1.5, 0.5]],
                "zero": [[0, 1, 0, 0]],
            }[basis]
            weights = phase[:, None] ** np.arange(len(powers)) @ np.array(powers)
            interpolation = np.zeros((len(steps), num_nodes))
            for neighbor in range(4):
                np.add.at(interpolation, (steps, np.clip(node + neighbor - 1, 0, num_nodes - 1)), weights[:, neighbor])
        else:
            if np.ndim(basis) != 2 or np.shape(basis)[1] != num_nodes:
                raise ValueError("an interpolation basis needs one column per node")
            interpolation = np.asarray(basis)[np.minimum(steps, len(basis) - 1)]
        with wp.ScopedDevice(self.device):
            self.interpolation = wp.array(interpolation, dtype=float)
            # a shift moves node j to the plan's time ctrl_steps later, fading to zero past the horizon
            shifted_steps = steps[config.ctrl_steps :: config.node_steps]
            tail = np.clip(1 - (shifted_steps - config.horizon_steps) / config.ctrl_steps, 0, 1)
            self.shift = wp.array(tail[:, None] * interpolation[config.ctrl_steps :: config.node_steps], dtype=float)
            # --- the costs: each reward's running and terminal scale; `CostReward`s on the rollouts' clock ---
            self.clock = wp.array([0, 0, config.horizon_steps], dtype=int)  # [t0, t, horizon]
            self.names = list(rollout.rewards)
            costs = {  # each `CostReward` reward's component
                name: self.model.component(mdp.CostReward, name)
                for name, reward in rollout.rewards.items()
                if reward.fn is mdp.CostReward.cost
            }
            scales = []
            for name in self.names:
                running, cost = -rollout.rewards[name].weight, costs.get(name)
                terminal = None if cost is None else cost.terminal
                scales.append([running, running * config.terminal_scale if terminal is None else terminal])
                if cost is not None:
                    cost.resolve(self.model, self.clock, worlds)
            self.scales = wp.array(np.reshape(scales, (-1, 2)), dtype=float)
            self.term_cost = wp.zeros((len(self.names), batch_size * worlds), dtype=float)
            # --- one Warp graph per step when Warp alone runs it: `CostReward`s, a `ReferenceTarget` on `ctrl` ---
            driver = self.model.devices[rollout.actions.device]
            referenced = rollout.actions.fn is mdp.ReferenceTarget.targets  # also a subclass's, if it keeps it
            in_order = isinstance(driver, MotorDriver) or (isinstance(driver, SimDriver) and driver.in_order)
            self.fast = referenced and in_order and len(costs) == len(self.names)  # its commands are `ctrl` itself
            self.targets = self.model.component(mdp.ReferenceTarget, "action") if self.fast else None
            self.terms = [costs[name] for name in self.names] if self.fast else []
            # --- the commands' bounds about the action's reference, for `clamp_draws` ---
            if env.config.actions.fn is mdp.ReferenceTarget.targets:
                action = env.component(mdp.ReferenceTarget, "action")  # the env's: current when a plan starts
                self.ref, self.bounds = wp.from_torch(action.ref.contiguous()), wp.from_torch(action.bounds)
            else:
                self.ref, self.bounds = (
                    wp.zeros((1, 1, n), dtype=float),
                    wp.array(np.tile([-np.inf, np.inf], (n, 1)), dtype=float),
                )
            # --- buffers ---
            self.snapshot = env.get_state()  # the env's state, which every rollout starts from
            self.action = wp.zeros((1, batch_size * worlds, n), dtype=float)  # the rollouts' action this step
            self.commands = wp.zeros((config.ctrl_steps, batch_size, n), dtype=float)
            self.draw_cost = wp.zeros(batch_size * worlds, dtype=float)
            self.costs = wp.zeros((max(config.max_iterations, 1), batch_size, 2), dtype=float)
            """Each iteration's plan cost (draw zero) and cheapest-draw cost, per world."""
            nodes = wp.zeros((batch_size, num_nodes * n), dtype=wp.float32)
        self.plan_values = VarValues({_Key.NODES: VectorVar(nodes)})
        self.execution = self.plan_values.get(_Key.NODES).x
        self.shifted = wp.zeros_like(self.execution)
        self.graphs = {}
        self._revision = getattr(self.model.sim, "graph_revision", None)  # Sim's
        # --- fixed node noise, `std_growth` times larger at the last node; plans move to their draws' weighted mean ---
        ramp = np.clip((np.arange(num_nodes) - 1) / max(config.horizon_steps // config.node_steps - 1, 1), 0, 1)
        std = config.ctrl_std
        if isinstance(std, dict):  # by name: each action's first regex that matches ("" matches every name)
            std = [next(v for k, v in std.items() if re.search(k, a)) for a in env.action_names]
        node_std = (config.std_growth ** ramp[:, None] * np.broadcast_to(std, n)).astype(np.float32)
        if not (isinstance(basis, str) and basis == "zero"):  # it holds the last action, but for its drawn share
            node_std[0] *= np.broadcast_to(np.asarray(config.first_node_noise, np.float32), n)
        self.sampler = GaussianSampler(
            config.num_samples, num_nodes * n, batch_size, init_std=0.0, min_std=0.0, gamma=config.std_gamma,
            temperature=config.temperature, seed=config.seed, noise_decay=config.noise_decay,
            elite_ratio=config.elite_ratio, mean_elites=True, wide_ratio=config.wide_ratio,
            wide_scale=config.wide_scale, device=self.device, var_key=_Key.NODES,
        )  # fmt: skip
        with wp.ScopedDevice(self.device):
            self.node_std = wp.array(np.tile(node_std.reshape(1, -1), (batch_size, 1)), dtype=wp.float32)
        wp.copy(self.sampler.std_reset, self.node_std)
        if config.clamp_draws:  # the bounds the sampler clamps the draws to, set each plan
            self.sampler.lower, self.sampler.upper = wp.zeros_like(self.execution), wp.zeros_like(self.execution)

    def _build(self, nodes: wp.array):
        """Capture the rollouts' reset, action and scoring graphs; the sim's step keeps its own, which stops early."""
        import torch

        config, model, worlds = self.config, self.model, self.batch_size * self.config.num_samples
        values, action = wp.to_torch(self.term_cost), wp.to_torch(self.action)[0]

        def reset():
            self.clock[1:2].zero_()
            self.draw_cost.zero_()
            model.set_state(self.snapshot)

        def act():
            wp.launch(
                _compute_action_kernel, (worlds, 1, self.n), [nodes, self.interpolation, self.clock], [self.action]
            )
            model.act(action)

        def score():
            model.score()
            if self.names:
                torch.stack([model.reward_values[name] for name in self.names], out=values)
            wp.launch(_compute_step_cost_kernel, worlds, [self.term_cost, self.scales, self.clock], [self.draw_cost])

        def score_act():  # one launch for a step's scoring and the next one's action (unused after the last step)
            score()
            act()

        rt, steps, ctrl = self.targets, wp.from_torch(model.steps), model.sim.data.ctrl
        terms = [cost.term for cost in self.terms]

        def fast_step():  # the same step in Warp launches alone, as one Warp graph
            wp.launch(
                _compute_action_kernel, (worlds, 1, self.n), [nodes, self.interpolation, self.clock], [self.action]
            )
            rt.write(model, self.action[0], ctrl)
            model.sim.step()
            wp.launch(_tick_steps_kernel, worlds, outputs=[steps])
            self.term_cost.zero_()
            for i, term in enumerate(terms):
                term.compute_weighted_cost(None, out_cost=self.term_cost[i])
            wp.launch(_compute_step_cost_kernel, worlds, [self.term_cost, self.scales, self.clock], [self.draw_cost])

        bodies = [("reset", reset), ("act", act), ("step", model.sim.step), ("score_act", score_act)]
        if self.fast:
            bodies = [("reset", reset), ("act", lambda: None), ("step", fast_step), ("score_act", lambda: None)]
        for name, body in bodies:
            body()
            if not self.device.is_cuda or config.cuda_graph_mode != "step":
                self.graphs[name] = body
            elif body is fast_step:  # Warp's own capture, in which the sim's solver may stop early
                with wp.ScopedCapture(self.device) as capture:
                    body()
                self.graphs[name] = lambda graph=capture.graph: wp.capture_launch(graph)
            elif name == "reset" or not (self.fast or body == model.sim.step):  # torch's; the sim's step keeps its own
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph), wp.ScopedStream(wp.stream_from_torch(), sync_enter=False):
                    body()
                self.graphs[name] = graph.replay
            else:
                self.graphs[name] = body
        if self._revision is not None:  # the graphs read the arrays as capturing left them
            self._revision = model.sim.graph_revision

    def get_action(self, obs: Any = None) -> Any:
        """Refine every world's plan from the env's state; return its next `ctrl_steps` actions.

        Args:
            obs: Unused: the plan starts from the env's whole state, at its first world's step.

        Returns:
            The actions `(ctrl_steps, num_envs, len(action_names))`, a torch view of a reused buffer; then see `costs`.
        """
        config, env, sampler = self.config, self.env, self.sampler
        steps = wp.from_torch(env.steps)
        for name, value in env.get_state().items():
            if name in self.snapshot:
                self.snapshot[name].copy_(value)
        with wp.ScopedDevice(self.device):
            inputs = [steps, config.horizon_steps, config.ctrl_steps]
            wp.launch(_set_clock_kernel, dim=1, inputs=inputs, outputs=[self.clock, sampler.epoch])
            if config.clamp_draws:
                inputs = [self.ref, self.clock, config.node_steps, self.bounds]
                wp.launch(_set_node_bounds_kernel, self.execution.shape, inputs, [sampler.lower, sampler.upper])
            sampler.reset()
            if self._revision is not None and self._revision != self.model.sim.graph_revision:  # arrays replaced
                self.graphs, self._revision = {}, self.model.sim.graph_revision
            draws = sampler.sample(self.plan_values, None)
            if not self.graphs:
                self._build(draws.get(_Key.NODES).x)
            for iteration in range(config.max_iterations):
                self.graphs["reset"]()
                self.graphs["act"]()
                for _ in range(config.horizon_steps):
                    self.graphs["step"]()
                    self.graphs["score_act"]()
                inputs = [self.term_cost, self.scales, config.horizon_steps, config.num_samples, config.temperature]
                outputs = [self.draw_cost, sampler.temperatures, self.costs]
                wp.launch(_compute_draw_cost_kernel, dim=self.batch_size, inputs=[*inputs, iteration], outputs=outputs)
                draws = sampler.sample(draws, self.draw_cost)  # moves the plans, then draws again
            if config.std_range is not None:  # the next plan's noise
                inputs = [sampler.std, self.node_std, *config.std_range]
                wp.launch(_set_carried_std_kernel, self.batch_size, inputs, [sampler.std_reset])
            wp.launch(
                _set_clock_kernel, dim=1, inputs=[steps, 0, config.ctrl_steps], outputs=[self.clock, sampler.epoch]
            )
            dim = (self.batch_size, config.ctrl_steps, self.n)
            wp.launch(_compute_action_kernel, dim, [self.execution, self.interpolation, self.clock], [self.commands])
            inputs = [self.execution, self.shift]  # the plans from `t0 + ctrl_steps` on
            wp.launch(_compute_shifted_nodes_kernel, dim=self.shifted.shape, inputs=inputs, outputs=[self.shifted])
            wp.copy(self.execution, self.shifted)
        return wp.to_torch(self.commands)

    def run(self, steps: int) -> "torch.Tensor":
        """Reset the env and the plans; plan and step through each plan's actions until `steps` steps have run.

        Args:
            steps: The env steps to run; the last plan's actions past them are dropped.

        Returns:
            Each world's `qpos` before the first step and after each, `(num_envs, steps + 1, nq)`.
        """
        import torch

        env = self.env
        self.reset()
        obs, _ = env.reset()
        qpos = [env.sim.data.torch.qpos.clone()]
        for t0 in range(0, steps, self.config.ctrl_steps):
            for action in self.get_action(obs)[: steps - t0]:
                obs, *_ = env.step(action)
                qpos.append(env.sim.data.torch.qpos.clone())
        return torch.stack(qpos, 1)

    def reset(self):
        """A new episode: zero plans, the configured noise and `config.seed`."""
        self.execution.zero_()
        wp.copy(self.sampler.std_reset, self.node_std)
        self.sampler.seed = self.config.seed


__all__ = ["SimMPC"]
