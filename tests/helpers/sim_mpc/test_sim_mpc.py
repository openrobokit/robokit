"""SimMPC on MuJoCo Warp worlds and the simulation terms; needs MuJoCo Warp and torch."""

import copy
import dataclasses
from typing import Any, Optional

import numpy as np
import pytest
import warp as wp

from robokit.costs import ContactCost, ControlCost, Cost, GraspCost, SensorCost, SimContext, StateCost
from robokit.helpers.sim_mpc import CartesianControl, SimMPC, SimMPCConfig, sim_context
from robokit.helpers.sim_mpc.sim_mpc import _Key
from robokit.opt.sampler import GaussianSampler
from robokit.opt.var_values import VarValues


mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")  # needs MuJoCo Warp
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

from robokit import mdp  # noqa: E402
from robokit.env import Action, Env, EnvConfig, Reward, Scene, Use  # noqa: E402
from robokit.sim import MotorDriver, Sim, SimDriver, build_sim  # noqa: E402


def make_sim(model: Any, nworld: int, data: Any) -> "Sim":
    """MuJoCo Warp's worlds from `data`, at the sizes the examples default to."""
    return build_sim(model, "mjwarp", nworld, data=data, nconmax=120, njmax=500)


XML = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="cart">
      <joint name="x" type="slide" axis="1 0 0" damping="5"/>
      <geom type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
  <actuator><position joint="x" kp="50"/></actuator>
  <sensor><jointpos name="x" joint="x"/><framepos name="p" objtype="body" objname="cart"/></sensor>
</mujoco>
"""


def _task(
    terms: dict,
    ctrl_ref: Any = ((0.0,),),
    model: Any = None,
    data: Any = None,
    terminal: Optional[dict] = None,
    **action,
) -> EnvConfig:
    """A task of `model` (an `MjModel` or one spec per instance) whose rewards are `terms`, one instance per world."""
    m = mujoco.MjModel.from_xml_string(XML) if model is None else model
    scene = Scene(m, data=data, nconmax=120, njmax=500)  # several specs: an even split of the worlds
    costs = {k: Use(mdp.CostReward, term=t, terminal=(terminal or {}).get(k)) for k, t in terms.items()}
    num_envs = 1 if np.ndim(ctrl_ref) < 3 else len(ctrl_ref)
    return EnvConfig(num_envs=num_envs, dt=0.01, scene=scene, devices={"robot": SimDriver}, observations={},
                     components={"action": Use(mdp.ReferenceTarget, ref=ctrl_ref, **action), **costs},
                     actions=Action(mdp.ReferenceTarget.targets, device="robot"),
                     rewards={k: Reward(mdp.CostReward.cost, weight=-1.0) for k in terms})  # fmt: skip


def _run(env: Env, mpc: SimMPC, steps: int) -> np.ndarray:
    """Each world's `qpos` before each of `steps` env steps, `(worlds, steps, nq)`."""
    qpos, obs = [], env.get_observation()
    for _ in range(steps // mpc.config.ctrl_steps):
        for action in mpc.get_action(obs):
            qpos.append(env.sim.data.torch.qpos.clone())
            obs, *_ = env.step(action)
    return torch.stack(qpos, 1).cpu().numpy()


def _evaluate(model, data, term: Cost, clock=(0, 0, 1), forward: bool = False) -> float:
    """One term's cost on `data` as the executed world of a single instance."""
    sim = make_sim(model, 1, data)
    if forward:
        sim.forward()
    context = sim_context(sim) | {
        SimContext.CLOCK: wp.array(clock, dtype=int),
        SimContext.NUM_INSTANCES: 1,
        SimContext.WORLDS_PER_INSTANCE: 1,
    }
    term, out = copy.copy(term), wp.zeros(1, dtype=float)
    term.resolve(None, context)
    term.compute_weighted_cost(None, out_cost=out)
    return float(out.numpy()[0])


@wp.kernel
def _one_kernel(out: wp.array(dtype=float)):
    out[wp.tid()] += 1.0


class _OneCost(Cost):
    def compute_weighted_cost(self, var_values, *, out_cost: wp.array):
        wp.launch(_one_kernel, dim=out_cost.shape[0], outputs=[out_cost])


def _plan_cost(env: Env, mpc: SimMPC, t0: int = 0) -> float:
    """The cost of the plan the last iteration drew around (draw zero), planning from the env's state at step `t0`."""
    env.steps.fill_(t0)
    mpc.get_action()
    return float(mpc.costs.numpy()[-1, 0, 0])


class TestSimMPCExecution:
    def test_reset_matches_new(self):
        """After `reset`, a planner plans a new episode as a new planner does."""
        task = _task({"x": SensorCost(np.full((1, 4), 0.2), {"x": 100.0})})
        config = SimMPCConfig(ctrl_std=0.5, num_samples=16, horizon_steps=8, node_steps=4, ctrl_steps=4)
        env = Env(task)
        mpc = SimMPC(config, env)
        _run(env, mpc, 24)
        env.sim.reset(wp.ones(1, dtype=int))
        env.reset()
        mpc.reset()
        again = _run(env, mpc, 24)
        new_env = Env(task)
        np.testing.assert_allclose(again, _run(new_env, SimMPC(config, new_env), 24), atol=1e-6)

    def test_warp_step_matches_env_step(self):
        """Rollouts of `CostReward`s and a `ReferenceTarget` run in Warp alone and plan as the env's step does."""
        terms = {"x": SensorCost(np.full((1, 4), 0.2), {"x": 100.0}), "u": ControlCost(0.01)}
        task = _task(terms, np.full((1, 1), 0.05))
        other = dataclasses.replace(task, rewards={**task.rewards, "zero": Reward(lambda env: env.steps.float(), 0.0)})
        config = SimMPCConfig(ctrl_std=0.5, num_samples=16, horizon_steps=8, node_steps=4, ctrl_steps=4)
        runs = []
        for rollouts in (task, other):
            env = Env(dataclasses.replace(task, rewards={}))
            mpc = SimMPC(config, env, rollouts)
            runs.append((mpc.fast, _run(env, mpc, 24)))
        assert [fast for fast, _ in runs] == [True, False]
        assert np.array_equal(runs[0][1], runs[1][1])

    @pytest.mark.regression("#791")
    @pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs")
    def test_step_keeps_the_sims_graph(self):
        """Not one Warp graph a step: the sim's step keeps its own graph, whose solver stops early, not torch's."""
        task = _task({"x": SensorCost(np.full((1, 4), 0.2), {"x": 100.0})})
        task = dataclasses.replace(task, rewards={**task.rewards, "zero": Reward(lambda env: env.steps.float(), 0.0)})
        env = Env(dataclasses.replace(task, rewards={}))
        mpc = SimMPC(SimMPCConfig(num_samples=4, horizon_steps=4, node_steps=2, ctrl_steps=2), env, task)
        mpc.get_action()
        assert not mpc.fast
        assert mpc.graphs["step"] == mpc.model.sim.step

    @pytest.mark.regression("#607")
    def test_reference_target_subclass_runs_fast(self):
        """A `ReferenceTarget` subclass (dex coin's `Commands`) runs as one graph within its bounds."""

        class Commands(mdp.ReferenceTarget):
            pass

        task = _task({"u": ControlCost(1)})
        task = dataclasses.replace(
            task,
            components={**task.components, "action": Use(Commands, bounds=np.array([[-0.1, 0.1]]))},
            actions=Action(Commands.targets, device="robot"),
        )
        mpc = SimMPC(SimMPCConfig(num_samples=4, horizon_steps=4, node_steps=2, ctrl_steps=2), Env(task))
        assert mpc.fast
        np.testing.assert_allclose(mpc.bounds.numpy(), [[-0.1, 0.1]])

    @pytest.mark.regression("#637")
    def test_site_actuators_run_fast(self):
        """A site actuator (an ALOHA insert) is planned with the rest through a `MotorDriver`, as one graph."""
        xml = XML.replace('kp="50"/>', 'kp="50"/><motor site="s" gear="1 0 0 0 0 0"/>').replace(
            'mass="1"/>', 'mass="1"/><site name="s"/>'
        )
        task = _task({"u": ControlCost(1)}, ((0.0, 0.0),), mujoco.MjModel.from_xml_string(xml))
        task = dataclasses.replace(task, devices={"robot": MotorDriver})
        mpc = SimMPC(
            SimMPCConfig(ctrl_std=(0.1, 0.2), num_samples=4, horizon_steps=4, node_steps=2, ctrl_steps=2), Env(task)
        )
        assert mpc.fast
        assert mpc.n == 2

    @pytest.mark.parametrize("interpolation", ["linear", "cubic", "zero"])
    def test_automatic_boundary_matches_interpolant(self, interpolation: str):
        config = SimMPCConfig(
            ctrl_std=1.0, num_samples=8, horizon_steps=4, node_steps=2, ctrl_steps=1, interpolation=interpolation
        )
        solver = SimMPC(config, Env(_task({})))
        assert (solver.sampler.std_reset.numpy()[0, 0] > 0) == (interpolation == "zero")

    @pytest.mark.parametrize("custom", [False, True])
    def test_native_spline(self, custom: bool):
        spline = np.column_stack([1 - np.arange(5) / 4, np.arange(5) / 4])
        config = SimMPCConfig(
            ctrl_std=0.0, num_samples=8, horizon_steps=4, node_steps=4, ctrl_steps=4,
            interpolation=spline if custom else "linear",
        )  # fmt: skip
        env = Env(_task({}, bounds=np.array([[-0.6, 0.6]])))
        solver = SimMPC(config, env)
        solver.execution.assign(np.array([[1, -1]], np.float32))
        actions = solver.get_action()  # no node noise: the assigned plan's actions
        np.testing.assert_allclose(actions[:, 0, 0].cpu().numpy(), [1, 0.5, 0, -0.5], atol=1e-7)
        env.step(actions[0])
        assert env.sim.data.ctrl.numpy()[0, 0] == pytest.approx(0.6)  # within the action's bounds

    @pytest.mark.parametrize("clamp", [False, True])
    def test_draws_within_command_bounds(self, clamp: bool):
        """With `clamp_draws`, every draw's node offsets stay within the command bounds about the reference."""
        config = SimMPCConfig(
            ctrl_std=1.0, num_samples=64, horizon_steps=4, node_steps=2, ctrl_steps=2, max_iterations=2,
            interpolation="zero", clamp_draws=clamp,
        )  # fmt: skip
        env = Env(_task({"u": ControlCost(1)}, np.ones((10, 1)), bounds=np.array([[-0.1, 0.1]])))
        mpc = SimMPC(config, env)
        mpc.get_action()
        draws = mpc.sampler.draws.get(_Key.NODES).x.numpy()
        assert (draws.min() == pytest.approx(-1.1) and draws.max() == pytest.approx(-0.9)) == clamp

    def test_sensor_tracking(self):
        """With a zero control reference, only SensorCost moves the cart from 0.1 m onto a ramp to 0.3 m."""
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        data.qpos[0] = 0.1
        mujoco.mj_forward(model, data)
        target = np.interp(np.arange(200), [0, 50], [0.1, 0.3])
        sensor = np.zeros((200, 4))
        sensor[:, 0] = sensor[:, 1] = target
        config = SimMPCConfig(num_samples=64, horizon_steps=30, node_steps=10, ctrl_steps=10, max_iterations=4, seed=3)
        env = Env(_task({"x": SensorCost(sensor, {"x": 100.0, "p": [100.0, 0.0, 0.0]})}, model=model, data=data))
        qpos = _run(env, SimMPC(config, env), 100)[0]
        assert qpos[0, 0] == np.float32(0.1)
        assert abs(qpos[-1, 0] - 0.3) < 0.03


class TestSimMPCNoise:
    @pytest.mark.parametrize(("first", "decay", "growth"), [(False, 1.0, 1.0), (True, 0.5, 4.0)])
    def test_noise_schedule_and_first_node(
        self, first: bool, decay: float, growth: float, monkeypatch: pytest.MonkeyPatch
    ):
        """Iteration `i` draws free node `j` at `ctrl_std * std_growth**((j - 1) / 2) * noise_decay**i`; node 0 too."""
        config = SimMPCConfig(
            num_samples=16, horizon_steps=30, node_steps=10, ctrl_steps=10, max_iterations=3, first_node_noise=float(first),
            noise_decay=decay, std_growth=growth,
        )  # fmt: skip
        mpc = SimMPC(config, Env(_task({"x": SensorCost(np.full((100, 1), 0.3), {"x": 100.0})})))
        monkeypatch.setattr(GaussianSampler, "_fusable", lambda self, var: False)  # CUDA's fused draws skip `fill`
        stds, fill = [], mpc.sampler.fill
        mpc.sampler.fill = lambda *args: (stds.append(mpc.sampler.std.numpy()[0].copy()), fill(*args))[1]
        mpc.get_action()
        expected = 0.1 * np.array([1.0 if first else 0.0, 1.0, growth**0.5, growth])
        np.testing.assert_allclose(stds, [expected * decay**i for i in range(4)], rtol=1e-6)  # and after the last


class TestSimMPCRollouts:
    def test_reset_state_and_time(self):
        """Every rollout starts from the env's state, at its time; a cost scales by `terminal` at the horizon's end."""
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        data.qpos[0], data.qvel[0], data.time = 0.2, 1.0, 0.5
        mujoco.mj_forward(model, data)
        config = SimMPCConfig(
            ctrl_std=0.0, num_samples=8, horizon_steps=2, node_steps=1, ctrl_steps=1, max_iterations=1
        )
        env = Env(_task({"one": _OneCost()}, model=model, data=data, terminal={"one": 3.0}))
        mpc = SimMPC(config, env)
        mpc.get_action()
        assert mpc.costs.numpy()[0, 0, 0] == pytest.approx((1.0 + 3.0) / 2)
        mujoco.mj_step(model, data)
        mujoco.mj_step(model, data)
        assert mpc.model.sim.data.qpos.numpy()[0] == pytest.approx(data.qpos, abs=1e-6)
        assert mpc.model.sim.data.time.numpy()[0] == pytest.approx(data.time)


class TestSimMPCUpdate:
    @pytest.mark.parametrize("elite_ratio", [0.0, 0.2])
    def test_weighted_mean(self, elite_ratio: float):
        """Each iteration records the plan's and cheapest draw's costs and moves to the draws' softmax mean."""
        config = SimMPCConfig(
            ctrl_std=0.3, num_samples=81, horizon_steps=4, node_steps=1, ctrl_steps=1, max_iterations=2,
            elite_ratio=elite_ratio,
        )  # fmt: skip
        mpc = SimMPC(config, Env(_task({"u": ControlCost(1)}, np.ones((10, 1)))))
        updates, sample = [], mpc.sampler.sample

        def capture(var: VarValues, scores: Optional[wp.array]) -> VarValues:
            if scores is not None:
                plan, draws = (x.get(_Key.NODES).x.numpy().copy() for x in (mpc.plan_values, mpc.sampler.draws))
                updates.append((plan[0], draws, scores.numpy().copy()))
            return sample(var, scores)

        mpc.sampler.sample = capture
        mpc.get_action()
        expected = []
        for _, draws, costs in updates:
            elite = np.sort(costs)[: max(2, int(elite_ratio * len(costs))) if elite_ratio else None]
            spread = elite.std() if elite_ratio else config.temperature * costs.std()
            weights = np.exp((costs.min() - costs) / (spread + 1e-9)) * (costs <= elite[-1])
            expected.append(weights @ draws / weights.sum())
        np.testing.assert_allclose(mpc.costs.numpy()[:, 0], [[c[0], c.min()] for _, _, c in updates], rtol=1e-6)
        np.testing.assert_allclose(updates[1][0], expected[0], atol=1e-6)
        assert mpc.model.sim.nworld == 81

    def test_carried_spread(self):
        """With `std_range`, the next plan draws at this plan's refit noise scale (RMS ratio); `reset` restores it."""
        config = SimMPCConfig(
            ctrl_std=0.3, num_samples=16, horizon_steps=4, node_steps=1, ctrl_steps=1, max_iterations=1,
            std_gamma=0.5, std_range=(0.0, 10.0),
        )  # fmt: skip
        mpc = SimMPC(config, Env(_task({"u": ControlCost(1)}, np.ones((10, 1)))))
        node_std = mpc.sampler.std_reset.numpy().copy()
        mpc.get_action()
        drawn = node_std[0] > 0
        scale = np.sqrt(np.mean((mpc.sampler.std.numpy()[0, drawn] / node_std[0, drawn]) ** 2))
        assert scale != pytest.approx(1.0)
        np.testing.assert_allclose(mpc.sampler.std_reset.numpy(), scale * node_std, rtol=1e-5)
        mpc.reset()
        np.testing.assert_allclose(mpc.sampler.std_reset.numpy(), node_std)


class TestSimulationCosts:
    @pytest.mark.parametrize("residual", ["quaternion", "yaw", "yaw_unwrapped"])
    def test_orientation_residual(self, residual: str):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="b"><freejoint/><geom size="0.1"/></body></worldbody>'
            '<sensor><framequat name="q" objtype="body" objname="b"/></sensor></mujoco>'
        )
        data = mujoco.MjData(model)
        angle = np.deg2rad(179)
        data.qpos[3:7] = [np.cos(angle / 2), 0, 0, -np.sin(angle / 2)]
        mujoco.mj_forward(model, data)
        ref = np.array([[np.cos(angle / 2), 0, 0, np.sin(angle / 2)]])
        expected = 2 * (2 * angle if residual == "yaw_unwrapped" else np.deg2rad(2)) ** 2
        cost = _evaluate(model, data, SensorCost(ref, {"q": 2.0}, residual=residual))
        assert cost == pytest.approx(expected, rel=2e-5, abs=1e-7)

    def test_world_steps_index_each_world(self):
        """With `WORLD_STEPS`, each world reads its own instance and step; its residuals' `0.5 |r|^2` is its cost."""
        model = mujoco.MjModel.from_xml_string(XML)
        base = sim_context(make_sim(model, 2, mujoco.MjData(model))) | {
            SimContext.NUM_INSTANCES: 1,
            SimContext.WORLDS_PER_INSTANCE: 2,
        }
        ref = np.arange(8.0)[:, None] * np.ones((1, model.nu))

        def evaluate(clock: tuple, steps: Optional[list] = None) -> tuple:
            term, cost = copy.copy(ControlCost(1.0, ref)), wp.zeros(2, dtype=float)
            extra = {} if steps is None else {SimContext.WORLD_STEPS: wp.array(steps, dtype=wp.vec2i)}
            term.resolve(None, base | {SimContext.CLOCK: wp.array(clock, dtype=int)} | extra)
            term.compute_weighted_cost(None, out_cost=cost)
            residual = term.compute_weighted_residual(None, out_residual=wp.zeros((2, term.residual_dim)))
            return cost.numpy(), 0.5 * (residual.numpy() ** 2).sum(1)

        (mixed, half_squared), at_1, at_3 = (
            evaluate((2, 0, 8), [(0, 1), (0, 3)]),
            evaluate((2, 1, 8)),
            evaluate((2, 3, 8)),
        )
        np.testing.assert_allclose(mixed, [at_1[0][0], at_3[0][1]])
        np.testing.assert_allclose(half_squared, mixed, rtol=1e-6)

    def test_hinge_control_and_squared_tracking(self):
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        data.qpos[0], data.ctrl[0] = 0.2, 0.25
        mujoco.mj_forward(model, data)
        costs = [
            SensorCost(np.zeros((2, 4)), {"p": [2, 0, 0]}, hinge=0.03),
            ControlCost(0.001),
            StateCost(np.zeros((2, 1)), np.zeros((2, 1)), np.array([3.0]), squared=True),
        ]
        for cost, expected in zip(costs, [0.05, 0.001 * 0.25**2, 0.36]):
            assert _evaluate(model, data, cost) == pytest.approx(expected, rel=1e-5)
        with pytest.raises(ValueError, match="quaternion"):
            _evaluate(model, data, SensorCost(np.zeros((2, 4)), {"p": 1.0}, residual="quaternion"))

    @pytest.mark.parametrize("scheduled", [False, True])
    def test_pose_tolerance_and_weight_schedule(self, scheduled: bool):
        """The dead zone shrinks free-joint pose errors but not scalar joints; a weight schedule is read per step."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint type="slide"/><geom size=".1"/></body>'
            '<body pos="0 1 0"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        data.qpos[:2] = 0.02  # the slide joint and the free body's x, 2 cm off each
        qpos_ref, qvel_ref = np.tile(model.qpos0, (2, 1)), np.zeros((2, model.nv))
        weight = np.stack([np.full(model.nv, 999.0), np.ones(model.nv)]) if scheduled else np.ones(model.nv)
        cost = StateCost(qpos_ref, qvel_ref, weight, pose_tolerance=0.01)  # stepping from 0 reads row 1
        assert _evaluate(model, data, cost) == pytest.approx(np.hypot(0.02, 0.01), rel=1e-5)
        with pytest.raises(ValueError, match="dof_weight"):
            _evaluate(model, data, StateCost(qpos_ref, qvel_ref, np.ones((3, model.nv))))

    @pytest.mark.parametrize("object_frame", [True, False])
    def test_grasp_schedule_and_frame(self, object_frame: bool):
        """Offset, weight and tolerance rows are those of the state after the step; offsets rotate with the object."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="hand" pos="0.1 0 0.17"><geom size="0.01"/></body>'
            '<body name="box" euler="0 0 90"><geom type="box" size="0.05 0.05 0.05"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        offset = np.array([[9, 9, 9], [0, -0.1, 0.2] if object_frame else [0.1, 0, 0.2], [0, 0, 0]])
        cost = GraspCost("hand", "box", offset, [0, 2, 5], [0, 0.01, 0], object_frame)
        costs = [_evaluate(model, data, cost, clock) for clock in ([0, 0, 1], [1, 0, 1])]
        assert costs == pytest.approx([2 * (0.03 - 0.01), 5 * np.hypot(0.1, 0.17)], rel=1e-5)

    def test_contact_targets_and_tracking_schedule(self):
        """A foot 0.25 m above the floor, detected through a wide margin, inside its target disc."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.1"/><body pos="0 0 0.3"><freejoint/>'
            '<geom name="foot" size="0.05" margin="1" gap="0.999"/></body></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        cost = ContactCost(["foot"], np.zeros((1, 1, 2)), np.full((1, 1), 0.1), weight=2.0)
        assert _evaluate(model, data, cost, forward=True) == pytest.approx(-2.0 * 0.75, rel=1e-5)
        floor, foot = np.arange(model.ngeom) == 0, np.arange(model.ngeom) == 1
        qpos_ref = np.tile(data.qpos, (2, 1))
        desired = StateCost(qpos_ref, np.zeros((2, 6)), np.zeros(6), contacts=[(floor, foot, np.ones(2), 3.0)])
        assert _evaluate(model, data, desired, forward=True) == pytest.approx(3.0)  # wanted, but not touching

    def test_instance_references(self):
        """Each instance's worlds read its own row of a reference with a leading instance axis; a Warp one in place."""
        model = mujoco.MjModel.from_xml_string(XML)
        sim = make_sim(model, 4, mujoco.MjData(model))
        context = sim_context(sim) | {
            SimContext.CLOCK: wp.array([0, 0, 1], dtype=int),
            SimContext.NUM_INSTANCES: 2,
            SimContext.WORLDS_PER_INSTANCE: 2,
        }
        reference = np.zeros((2, 3, 4))
        reference[1, :, 0] = 0.5
        shared = wp.array(reference, dtype=float)
        for ref in [reference, shared]:
            term, out = SensorCost(ref, {"x": 2.0}), wp.zeros(4, dtype=float)
            term.resolve(None, context)
            term.compute_weighted_cost(None, out_cost=out)
            np.testing.assert_allclose(out.numpy(), [0, 0, 0.5, 0.5])
        shared.zero_()  # the owner rewrites it between plans
        out.zero_()
        term.compute_weighted_cost(None, out_cost=out)
        np.testing.assert_allclose(out.numpy(), 0)


class TestSimMPCBatch:
    @staticmethod
    def _instance(start: float, target: float, offset: float) -> tuple:
        sensor = np.zeros((80, 4))
        sensor[:, :2] = target
        return start, sensor, np.full((80, 1), offset)

    def _run(self, *instances: tuple, model: Any = None, device: str = "cpu", mode: str = "step") -> np.ndarray:
        """SimMPC on one world per instance of `model` (or of its scenes); keeps the planner."""
        starts, sensor, ctrl_ref = zip(*instances)
        config = SimMPCConfig(
            cuda_graph_mode=mode, num_samples=16, horizon_steps=20, node_steps=10, ctrl_steps=10, max_iterations=3
        )
        terms = {"x": SensorCost(np.stack(sensor), {"x": 100.0}), "u": ControlCost(0.01)}
        with wp.ScopedDevice(device), torch.device(device):  # also runs natively on the CPU device
            env = Env(_task(terms, np.stack(ctrl_ref), model=model))
            self.mpc = mpc = SimMPC(config, env)
            assert mpc.model.sim.nworld == len(instances) * 16
            env.sim.data.qpos.assign(np.array(starts, np.float32)[:, None])
            return _run(env, mpc, 40)

    @pytest.mark.slow
    def test_first_instance_matches_a_single_run(self):
        """The first instance equals a single run; the second follows its own start, reference and `ctrl_ref`."""
        a, b = self._instance(0.1, 0.3, 0.0), self._instance(-0.1, -0.2, 0.05)
        batch, swapped = self._run(a, b), self._run(b, a)
        assert np.array_equal(batch[0], self._run(a)[0])
        assert np.array_equal(swapped[0], self._run(b)[0])
        assert batch[1, 0, 0] == np.float32(-0.1)
        assert abs(batch[1, -1, 0] + 0.2) < 0.05

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs")
    def test_step_graphs_match_eager_kernels(self):
        """Step graphs plan and execute exactly what eager launches do."""
        a, b = self._instance(0.1, 0.3, 0.0), self._instance(-0.1, -0.2, 0.05)
        eager = self._run(a, b, device="cuda:0", mode="none")
        assert np.array_equal(self._run(a, b, device="cuda:0"), eager)

    @pytest.mark.slow
    def test_scenes_that_differ(self):
        """Each instance's scene reaches all its worlds; the first instance matches a single run on its own scene."""
        a, b = self._instance(0.1, 0.3, 0.0), self._instance(-0.1, -0.2, 0.05)
        heavy = XML.replace('mass="1"', 'mass="4"')
        extra = XML.replace("</body>", '<geom size="0.01" mass="0"/></body>')  # the most geoms: the template
        single = self._run(b, model=mujoco.MjModel.from_xml_string(heavy))
        batch = self._run(b, a, model=[mujoco.MjSpec.from_string(x) for x in (heavy, extra)])
        assert np.array_equal(batch[0], single[0])
        assert np.array_equal(self.mpc.model.sim.model.body_mass.numpy()[:, 1], np.repeat([4.0, 1.0], 16))


class TestSimMPCControlOffset:
    @pytest.mark.parametrize("weight", [0.0, 0.2])
    def test_norm_of_offsets_from_reference(self, weight: float):
        """Constant offsets (0.3, 0.4) from a moving reference cost `weight * 0.5` per step."""
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><joint name="x" type="slide"/><joint name="y" type="slide" axis="0 1 0"/>'
            '<geom size=".1"/></body></worldbody><actuator><motor joint="x"/><motor joint="y"/></actuator></mujoco>'
        )
        ctrl_ref = np.arange(10)[:, None] * np.array([[0.1, -0.1]])
        config = SimMPCConfig(
            ctrl_std=0.0, num_samples=8, horizon_steps=4, node_steps=2, ctrl_steps=2, max_iterations=1, terminal_scale=1
        )
        env = Env(_task({"u": ControlCost(weight, ctrl_ref, norm=True)}, ctrl_ref, model=model))
        mpc = SimMPC(config, env)
        mpc.execution.assign(np.tile(np.float32([0.3, 0.4]), (1, mpc.num_nodes)))
        assert _plan_cost(env, mpc, 2) == pytest.approx(weight * 0.5, rel=1e-5, abs=1e-7)


class TestSimMPCCartesianControl:
    def test_matches_mujoco_jacobian_after_state_changes(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body name="a"><joint name="j0" axis="0 0 1"/><geom size="0.1"/>'
            '<body name="b" pos="0.4 0 0"><joint name="j1" axis="0 1 0"/><geom size="0.1"/></body>'
            '</body></worldbody><actuator><velocity joint="j0"/><velocity joint="j1"/></actuator></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        target = np.array([0.3, 0.1, 0.2])
        control = CartesianControl(
            model, "b", position_ref=target, position_gain=[1, 0.5, 0.2], rotation_gain=[0.1, 0.1, 0.1]
        )
        task = _task({}, np.zeros((1, 2)), model=model, data=data, bounds=np.full((2, 2), [-1, 1]), control=control)
        env = Env(task)
        for q in ([0.2, -0.1], [-0.5, 0.4]):
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
            mujoco.mj_jacBody(model, data, jp, jr, model.body("b").id)
            jac = np.vstack([jp, jr])
            error, angular = np.zeros(3), np.zeros(3)
            mujoco.mju_subQuat(error, np.array([1.0, 0, 0, 0]), data.body("b").xquat)
            mujoco.mju_rotVecQuat(angular, error, data.body("b").xquat)
            twist = np.r_[(target - data.body("b").xpos) * [1, 0.5, 0.2], 0.1 * angular]
            twist[:2] += [0.1, -0.2]
            expected = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), twist)
            env.sim.data.qpos.assign(np.array([q], np.float32))
            targets = env.component(mdp.ReferenceTarget).targets(env, torch.tensor([[0.1, -0.2]], device=env.device))
            assert targets[0].cpu().numpy() == pytest.approx(expected, rel=1e-4, abs=1e-6)


class TestNewton:
    def test_matches_mujoco(self):
        """A cart pendulum, one body (slide then hinge, one Newton joint), executes and senses like MuJoCo."""
        pytest.importorskip("newton")
        xml = (
            '<mujoco><option timestep="0.01"/><worldbody><body name="b"><joint name="x" type="slide" axis="1 0 0"/>'
            '<joint name="y" axis="0 1 0"/><geom size="0.05" pos="0 0 -0.3" mass="1"/></body></worldbody>'
            '<actuator><motor joint="x" gear="2"/><motor joint="y" ctrlrange="-0.1 0.1"/></actuator><sensor>'
            '<framepos name="p" objtype="xbody" objname="b"/><framezaxis name="z" objtype="xbody" objname="b"/>'
            '<subtreelinvel name="v" body="b"/></sensor></mujoco>'
        )
        model, ctrl = mujoco.MjModel.from_xml_string(xml), np.array([0.5, 0.3])
        data = mujoco.MjData(model)
        data.qpos[1] = 0.2
        task = EnvConfig(
            num_envs=1, dt=0.01, scene=Scene(model, data=data), physics="newton",
            devices={"robot": SimDriver}, observations={}, components={"action": Use(mdp.ReferenceTarget, ref=ctrl[None])},
            actions=Action(mdp.ReferenceTarget.targets, device="robot"),
        )  # fmt: skip
        config = SimMPCConfig(ctrl_std=0, num_samples=4, horizon_steps=2, node_steps=1, ctrl_steps=1, max_iterations=1)
        env = Env(task)
        mpc = SimMPC(config, env)
        data = mujoco.MjData(model)
        data.qpos[1] = 0.2
        for _ in range(50):
            assert env.sim.data.qpos.numpy()[0] == pytest.approx(data.qpos, abs=1e-4)
            env.step(mpc.get_action()[0])
            data.ctrl[:] = ctrl
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)  # an engine's sensors: of the state after the step
            assert env.sim.data.sensordata.numpy()[0] == pytest.approx(data.sensordata, abs=1e-4)
            assert env.sim.data.ctrl.numpy()[0] == pytest.approx([0.5, 0.1])
