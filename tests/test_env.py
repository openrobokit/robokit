import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from robokit.env import (
    Action,
    Component,
    Env,
    EnvConfig,
    Event,
    Observation,
    Reset,
    Reward,
    Scene,
    Termination,
    joint_indices,
    resample,
)
from robokit.helpers.motion_plan import MotionPlanResult


torch = pytest.importorskip("torch")
_PHYSICS = SimpleNamespace(build=lambda model, nworld, **options: model())  # physics that makes the scene's fake sim


class _Driver:
    """A one-world real driver that reaches each command at once and records it."""

    def __init__(self, joint_names: tuple):
        self.device, self.joint_names, self.q, self.commands = "cpu", joint_names, torch.zeros(1, len(joint_names)), []

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_measurement(self) -> dict:
        return {"q": self.q.clone()}

    def send_command(self, q: torch.Tensor):
        self.q = q.clone()
        self.commands.append(q[0].tolist())


class _Sim:
    """A stand-in sim of 3 worlds whose `q` takes each command after a step; `kinematics` counts the resets."""

    def __init__(self):
        self.q, self.ctrl, self.resets, self.joint_names, self.device = (
            torch.zeros(3, 1),
            torch.zeros(3, 1),
            0,
            ("a",),
            "cpu",
        )
        self.seeds = []

    def reseed(self, seed: int):
        self.seeds.append(seed)

    def step(self):
        self.q = self.ctrl.clone()

    def kinematics(self):
        self.resets += 1

    def get_measurement(self) -> dict:
        return {"q": self.q}

    def send_command(self, q: torch.Tensor):
        self.ctrl = q


class _Counter(Component):
    """A component: counts its steps since each world's reset."""

    def __init__(self, env: Env, start: int = 0):
        self.start, self.count = start, torch.full((env.num_envs,), start, device=env.device)

    def value(self, env: Env) -> torch.Tensor:
        return self.count.float()

    def step(self, env: Env):
        self.count = self.count + 1

    def reset(self, mask: torch.Tensor):
        self.count = torch.where(mask, self.start, self.count)


def _sim_config() -> EnvConfig:
    """3 worlds whose `q` follows twice the action; ends past 1 and after 2 steps; resets draw a start in [0, 1)."""

    def double(env: Env):
        env.sim.q = 2 * env.sim.q

    def start(env: Env, mask: torch.Tensor):
        env.sim.q = torch.where(mask[:, None], torch.rand(3, 1), env.sim.q)

    return EnvConfig(
        num_envs=3,
        dt=0.5,
        scene=Scene(_Sim),
        physics=_PHYSICS,
        devices={"joint": lambda sim: sim},
        actions=Action(lambda env, action, gain: gain * action, device="joint", gain=2.0),
        observations={
            "policy": [Observation(lambda env: env.measurements["joint"]["q"]), Observation(_Counter.value)],
            "critic": [Observation(lambda env: env.sim.q)],
        },
        components={"counter": _Counter},
        rewards={
            "q": Reward(lambda env: env.measurements["joint"]["q"][:, 0], weight=3.0),
            "count": Reward(_Counter.value, 1.0),
        },
        terminations={
            "big": Termination(lambda env: env.measurements["joint"]["q"][:, 0] > 1),
            "timeout": Termination(lambda env, steps: env.steps >= steps, time_out=True, steps=2),
        },
        resets={"start": Reset(start)},
        events={"double": Event(double)},
    )


class TestEnv:
    @pytest.mark.parametrize("rollout", [False, True], ids=["step", "rollout"])
    def test_interleaved_control(self, rollout: bool):
        """Each inner controller call sees the preceding physics result while action history advances once."""
        intervals = []

        def feedback(env: Env, action: torch.Tensor) -> torch.Tensor:
            intervals.append(env.sim_interval)
            return env.sim.q + action

        env = Env(
            EnvConfig(
                num_envs=3,
                dt=0.375,
                scene=Scene(_Sim),
                physics=_PHYSICS,
                devices={"joint": lambda sim: sim},
                actions=Action(feedback, device="joint", names=("goal",)),
                observations={"policy": [Observation(lambda env: env.sim.q)]},
                rewards={"q": Reward(lambda env: env.sim.q[:, 0], weight=1.0)},
                sim_steps=3,
            )
        )
        actions = torch.tensor([[0.25], [0.5], [1.0]])
        if rollout:
            obs, reward, *_ = env._rollout_step(actions, reset=False)
        else:
            obs, reward, *_ = env.step(actions)
        assert env.action_names == ("goal",)
        assert intervals == [0, 1, 2]
        assert env.sim_interval == 0
        torch.testing.assert_close(obs["policy"], 3 * actions)
        torch.testing.assert_close(reward, env.dt * 3 * actions[:, 0])
        torch.testing.assert_close(env.last_action, torch.zeros_like(actions))
        torch.testing.assert_close(env.steps, torch.ones_like(env.steps))

    def test_nonuniform_timing(self):
        """A 0.3 s segment, then a 0.7 s one: samples 0.15 s, then 0.233 s apart, never i * dt."""
        q_traj = np.arange(5, dtype=np.float32).reshape(1, 5, 1)
        time_traj = np.array([[0.0, 0.15, 0.3, 0.65, 1.0]], np.float32)
        result = MotionPlanResult(q_traj, time_traj, waypoint_indices=(0, 2, 4))
        q, t = result.interpolate_timed(0.25)
        np.testing.assert_allclose(t[0], [0.0, 0.15, 0.3, 0.3 + 0.7 / 3, 0.3 + 1.4 / 3, 1.0], atol=1e-6)
        speed = np.diff(q[0, :, 0]) / np.diff(t[0])
        assert speed.max() == pytest.approx(1 / 0.15, rel=1e-5)  # i * dt would read 4 rad/s and pass a 5 rad/s limit
        # resampled every 0.1 s, every row lies on the plan's two straight segments
        q_env = resample(t[0], q[0], 0.1)
        expected = np.interp(0.1 * np.arange(len(q_env)), [0.0, 0.3, 1.0], [0.0, 2.0, 4.0])
        np.testing.assert_allclose(q_env[:, 0], expected, atol=1e-5)
        with pytest.raises(ValueError, match="strictly increasing"):
            resample(np.array([0.0, 0.2, 0.1]), np.zeros((3, 1)), 0.1)
        with pytest.raises(KeyError, match="pinky_q1"):
            joint_indices(("joint1", "thumb_q1"), ("pinky_q1",))

    def test_runs_a_config(self):
        """Parts in order: action, sim step, parts' steps, ends, weighted rewards times dt, events, observations."""
        env = Env(_sim_config())
        assert env.sim.resets == 1
        assert env.action_names == ("a",)
        start, _ = env.reset(seed=0)
        torch.testing.assert_close(env.reset(seed=0)[0]["policy"], start["policy"])  # seeded: the same start
        assert env.sim.seeds == [0, 0]  # and the same randomization
        assert start["policy"].shape == (3, 2)
        assert start["critic"].shape == (3, 1)
        obs, reward, terminated, truncated, info = env.step(torch.tensor([[0.1], [0.6], [0.2]]))
        torch.testing.assert_close(reward, 0.5 * (3.0 * torch.tensor([0.2, 1.2, 0.4]) + 1.0))  # read before the event
        assert terminated.tolist() == [False, True, False]
        assert not truncated.any()
        assert set(info) == {"rewards"}
        assert float(info["rewards"]["q"]) == pytest.approx(0.6)
        torch.testing.assert_close(obs["policy"], torch.tensor([[0.2, 1.0], [1.2, 1.0], [0.4, 1.0]]))  # as measured
        torch.testing.assert_close(obs["critic"], torch.tensor([[0.4], [2.4], [0.8]]))  # the sim after the event
        obs, *_ = env.reset(options={"reset_mask": terminated})
        assert obs["policy"][:, 1].tolist() == [1.0, 0.0, 1.0]
        assert env.steps.tolist() == [1, 0, 1]
        _, _, terminated, truncated, _ = env.step(torch.zeros(3, 1))
        assert truncated.tolist() == [True, False, True]
        assert not terminated.any()
        env.weights["q"] = 0.0
        assert float(env.step(torch.zeros(3, 1))[1][0]) == pytest.approx(0.5 * 3.0)  # the count alone: 3 steps

    def test_state_round_trip(self):
        """`set_state` of a `get_state` replays the same steps; an env of k times the worlds takes each row k times."""
        pytest.importorskip("mujoco_warp")
        from robokit.tasks.classic_control.cartpole_swingup import SWINGUP

        config = replace(
            SWINGUP,
            num_envs=2,
            observations={"policy": [Observation(_Counter.value)]},
            components={"counter": _Counter},
        )
        env = Env(config)
        env.reset(seed=0)
        actions = torch.rand(6, 2, 1, device=env.device) * 2 - 1
        for action in actions[:3]:
            env.step(action)
        state = env.get_state()
        first = [env.step(action)[1] for action in actions[3:]]
        env.set_state(state)
        torch.testing.assert_close([env.step(action)[1] for action in actions[3:]], first)
        wide = Env(replace(config, num_envs=4))
        wide.set_state(state)
        torch.testing.assert_close(wide.sim.data.torch.qpos, state["sim/qpos"].repeat_interleave(2, 0))
        assert wide.component(_Counter).count.tolist() == [3, 3, 3, 3]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
    def test_graph_terms_replay_the_eager_values(self):
        """An eager CUDA rollout step of a `graph_terms` config replays each step's observations and rewards."""
        pytest.importorskip("mujoco_warp")
        from robokit.tasks.classic_control.cartpole import SWINGUP

        eager, graphed = (Env(replace(SWINGUP, num_envs=4)) for _ in range(2))
        for env in (eager, graphed):
            env.reset(seed=0)
        for a in (0.5, -1.0, 1.0):
            action = torch.full((4, 1), a, device=eager.device)
            obs, reward, *_ = eager.step(action)
            torch.testing.assert_close(graphed._rollout_step(action)[:2], (obs, reward))
        assert len(graphed._graphs) == 3  # the policy and critic observations and the reward

    def test_noise_and_nonzero_terminations(self):
        """An observation's `noise` adds U(-noise, noise) to its value; a termination ends the worlds where nonzero."""
        config = replace(
            _sim_config(),
            observations={"policy": [Observation(lambda env: env.sim.q, noise=0.1)]},
            terminations={"steps": Termination(lambda env: env.steps.float())},  # a count, not a flag
        )
        env = Env(config)
        noise = env.reset(seed=0)[0]["policy"] - env.sim.q
        assert 0.0 < float(noise.abs().max()) <= 0.1
        assert env.step(torch.zeros(3, 1))[2].tolist() == [True, True, True]

    def test_rollout_can_skip_empty_resets_before_staggered_timeouts(self):
        config = replace(
            _sim_config(),
            observations={"policy": [Observation(lambda env: env.sim.q, pure=True)]},
            resets={"start": Reset(lambda env, mask: env.sim.q.masked_fill_(mask[:, None], 0.0))},
            terminations={"timeout": Termination.after_steps(3)},
            skip_empty_reset=True,
        )
        separate, rollout = Env(config), Env(config)
        separate.steps[:] = rollout.steps[:] = torch.tensor([1, 0, 1])
        reset_after = rollout._rollout_reset_after()
        assert reset_after == 1
        action = torch.tensor([[0.2], [0.3], [0.5]])
        for i in range(4):
            _, reward, terminated, timeout, _ = separate.step(action)
            done = terminated | timeout
            expected = separate.reset(options={"reset_mask": done})[0]
            obs, actual_reward, actual_done, actual_timeout = rollout._rollout_step(action, reset=i >= reset_after)
            torch.testing.assert_close(
                (obs, actual_reward, actual_done, actual_timeout), (expected, reward, done, timeout)
            )
            torch.testing.assert_close(rollout.steps, separate.steps)
        assert rollout.sim.resets == separate.sim.resets - 1

    def test_rollout_noise_precedes_reset_sampling(self):
        config = replace(
            _sim_config(),
            observations={"policy": [Observation(lambda env: env.sim.q, noise=0.1, pure=True)]},
        )
        env = Env(config)
        action = torch.tensor([[0.2], [0.3], [0.8]])
        env.reset(seed=29)
        _, reward, terminated, timeout, _ = env.step(action)
        done = terminated | timeout
        obs = env.reset(options={"reset_mask": done})[0]
        rng = torch.get_rng_state()
        env.reset(seed=29)
        torch.testing.assert_close(env._rollout_step(action), (obs, reward, done, timeout))
        torch.testing.assert_close(torch.get_rng_state(), rng)

    @pytest.mark.parametrize("pure", [False, True])
    def test_rollout_retains_reward_cleared_by_reset(self, pure: bool):
        env = Env(
            replace(
                _sim_config(),
                observations={"policy": [Observation(lambda env: env.sim.q, pure=pure)]},
                resets={"clear": Reset(lambda env, mask: env.reward.zero_())},
            )
        )
        action = torch.full((3, 1), 0.8)
        _, reward, done, _ = env._rollout_step(action)
        assert done.all()
        torch.testing.assert_close(reward, torch.full((3,), 2.9))
        assert not env.reward.any()

    def test_observation_of_state_kept_in_place_is_a_copy(self):
        """A group's one observation may be state kept in place: each step's observation stays as it was."""
        state = torch.zeros(3, 1)
        env = Env(replace(_sim_config(), observations={"policy": [Observation(lambda env: state.copy_(env.sim.q))]}))
        env.reset(seed=0)
        first = env.step(torch.full((3, 1), 0.1))[0]["policy"]
        before = first.clone()
        env.step(torch.full((3, 1), 0.2))
        torch.testing.assert_close(first, before)

    @pytest.mark.regression("#536")
    def test_action_rate_reads_the_action_before_last(self):
        """`mdp.ActionRate`'s second difference reads the action before last, not the env's last action it updates."""
        from robokit import mdp

        config = replace(
            _sim_config(),
            components={"counter": _Counter, "rate": mdp.ActionRate},
            rewards={"rate": Reward(mdp.ActionRate.penalty, weight=1.0)},
            terminations={},
        )
        env = Env(config)
        env.reset(seed=0)
        for action in (0.5, -0.25, 1.0):
            info = env.step(torch.full((3, 1), action))[4]
        assert float(info["rewards"]["rate"]) == pytest.approx(1.25**2 + (1.0 + 0.5 + 0.5) ** 2)

    def test_real_robot_runs_the_action_and_observations(self):
        """Without a scene: no sim parts, devices read once connected, the same loop as in sim."""
        driver, config = _Driver(("a",)), _sim_config()
        observations = {"policy": config.observations["policy"]}
        real = Env(
            replace(config, num_envs=1, dt=1e-3, scene=None, devices={"joint": driver}, observations=observations)
        )
        assert real.get_observation() == {}
        assert real.component(_Counter).count.shape == (1,)
        real.connect()
        real.reset()
        for _ in range(4):
            obs, reward, terminated, truncated, info = real.step(torch.tensor([[0.25]]))
        assert driver.commands[-1] == [0.5]
        assert obs["policy"].tolist() == [[0.5, 4.0]]
        assert set(obs) == {"policy"}
        assert (reward.tolist(), terminated.tolist(), truncated.tolist(), set(info)) == (
            [0.0],
            [False],
            [False],
            {"rewards", "late"},
        )
        with pytest.raises(ValueError, match="worlds, 1"):
            real.step(torch.zeros(2))

    @pytest.mark.slow
    def test_real_robot_steps_at_dt(self):
        config = _sim_config()
        real = Env(EnvConfig(1, 0.05, {"joint": _Driver(("a",))}, config.actions, {}))
        real.reset()
        start = time.monotonic()
        for _ in range(6):
            real.step(torch.zeros(1, 1))
        assert 0.29 <= time.monotonic() - start < 0.6  # 6 ticks of 50 ms: never early, no drift
        time.sleep(0.15)  # a stall: the clock restarts instead of rushing to catch up
        assert real.step(torch.zeros(1, 1))[4]["late"]
        assert not real.step(torch.zeros(1, 1))[4]["late"]

    def test_follows_gymnasium_vector_env(self):
        """A hand-written `Env` is a gymnasium `VectorEnv` that resets only the worlds its mask marks, with spaces."""
        from gymnasium.vector import AutoresetMode, VectorEnv

        class Counter(Env):  # 3 worlds; each step adds the action, a reset draws a fresh start
            num_envs, device, dt, action_names, action_bound = 3, "cpu", 0.1, ("a",), torch.tensor([2.0])

            def __init__(self):
                self.q = torch.zeros(3, 1)

            def reset_worlds(self, mask: torch.Tensor):
                self.q = torch.where(mask[:, None], torch.rand(3, 1), self.q)

            def get_observation(self) -> dict:
                return {"q": self.q.clone(), "big": self.q > 1}

            def send_action(self, action: torch.Tensor) -> dict:
                self.q = self.q + action
                big = self.q[:, 0] > 1
                return {"reward": self.q[:, 0], "terminated": big, "truncated": ~big, "sum": self.q.sum()}

        env = Counter()
        assert isinstance(env, VectorEnv)
        assert env.metadata["autoreset_mode"] == AutoresetMode.DISABLED
        start, info = env.reset(seed=3)
        assert info == {}
        torch.testing.assert_close(env.reset(seed=3)[0]["q"], start["q"])  # seeded: the same start
        obs, reward, terminated, truncated, info = env.step(torch.tensor([[0.0], [1.5], [0.0]]))
        torch.testing.assert_close(reward, start["q"][:, 0] + torch.tensor([0.0, 1.5, 0.0]))
        assert terminated.tolist() == [False, True, False]
        assert truncated.tolist() == [True, False, True]
        assert set(info) == {"sum"}
        after, _ = env.reset(options={"reset_mask": terminated})
        torch.testing.assert_close(after["q"][[0, 2]], obs["q"][[0, 2]])  # the others keep their state
        assert float(after["q"][1, 0]) < 1
        assert (
            str(env.single_observation_space)
            == "Dict('big': Box(False, True, (1,), bool), 'q': Box(-inf, inf, (1,), float32))"
        )
        assert env.observation_space["q"].shape == (3, 1)  # pyright: ignore[reportIndexIssue]
        assert env.single_action_space.high.tolist() == [2.0]
        assert env.action_space.shape == (3, 1)
