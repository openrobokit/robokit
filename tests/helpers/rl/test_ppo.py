"""PPO: its normalizer, networks, loss, GAE and evaluation on the CPU; custom networks trained as one CUDA graph."""

import math
from types import SimpleNamespace
from typing import Literal, Tuple

import pytest
import torch
from torch import nn

from robokit.env import Action, Component, Env, EnvConfig, Observation, Policy, Reset, Reward, Scene, Termination
from robokit.helpers.rl.ppo import PPO, Model, Normalizer, PPOConfig, evaluate


pytestmark = pytest.mark.torch


class _Critic(nn.Module):
    def __init__(self, trunk: nn.Module, norm: nn.Module, out: int = 1):
        super().__init__()
        self.trunk, self.obs_normalizer, self.head = trunk, norm, nn.Linear(32, out)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(self.obs_normalizer(obs)))


class _Actor(_Critic):
    """NIST's std: a log-std parameter, clamped to the bounds."""

    squash = False

    def __init__(self, trunk: nn.Module, norm: nn.Module, actions: int):
        super().__init__(trunk, norm, actions)
        self.log_std = nn.Parameter(torch.zeros(actions))

    def dist(self, obs: torch.Tensor, std_range: Tuple[float, float]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self(obs), self.log_std.clamp(math.log(std_range[0]), math.log(std_range[1])).exp()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PPO's update is a CUDA graph")
class TestCustomNetworks:
    @pytest.mark.parametrize(("grad_clip", "reshuffle"), [("network", False), ("joint", True)])  # default, NIST's
    def test_shared_trunk(self, grad_clip: Literal["network", "joint"], reshuffle: bool):
        """A bandit paying actions near the observations: rewards rise over eager updates and graph replays."""
        torch.manual_seed(0)
        n, obs, f = 256, torch.randn(256, 3, device="cuda"), torch.zeros(256, dtype=torch.bool, device="cuda")

        class Bandit(Env):
            num_envs, device, dt, action_names = n, "cuda", 0.02, ("x", "y")

            def reset_worlds(self, mask: torch.Tensor):
                pass

            def get_observation(self) -> dict:
                return {"policy": obs, "critic": obs}

            def send_action(self, a: torch.Tensor) -> dict:
                return {"reward": -((a - obs[:, :2]) ** 2).sum(1), "terminated": f, "truncated": f, "rewards": {}}

        env = Bandit()
        trunk, norm = nn.Sequential(nn.Linear(3, 32), nn.ELU()), Normalizer(3)
        actor, critic = _Actor(trunk, norm, 2), _Critic(trunk, norm)
        config = PPOConfig(std_range=(1e-3, 2.0), grad_clip=grad_clip, reshuffle=reshuffle)
        learner = PPO(env, config, actor=actor, critic=critic)
        rewards, weights = [], [next(trunk.parameters()).detach().clone()]
        params = learner.opt.param_groups[0]["params"]
        assert len(params) == 7  # the trunk's 2, the heads' 4, the log-std
        for _ in range(30):
            learner.update(env)
            rewards.append(learner.reward.item())
            weights.append(next(trunk.parameters()).detach().clone())
        assert all(learner.opt.state[p]["step"].item() == 30 * config.epochs * config.minibatches for p in params)
        assert norm.count.item() == 30 * config.horizon * n
        assert not torch.equal(weights[0], weights[3])
        assert not torch.equal(weights[4], weights[-1])
        assert rewards[-1] - 1.0 > rewards[3] > rewards[0] + 0.5, rewards

    def test_label_loss_and_critic_rate(self):
        """`extra_loss` pulls the mean onto the `"label"`s, the critic keeps its rate, `squash` holds; rollout norms."""
        torch.manual_seed(0)
        obs, f = torch.randn(256, 3, device="cuda"), torch.zeros(256, dtype=torch.bool, device="cuda")
        label, sent = 0.5 * obs[:, :2], []

        class Labeled(Env):
            num_envs, device, dt, action_names = 256, "cuda", 0.02, ("x", "y")

            def reset_worlds(self, mask: torch.Tensor):
                pass

            def get_observation(self) -> dict:
                return {"policy": obs, "critic": obs, "label": label}

            def send_action(self, action: torch.Tensor) -> dict:
                sent.append(action.abs().max())
                return {"reward": torch.zeros(256, device="cuda"), "terminated": f, "truncated": f, "rewards": {}}

        env = Labeled()
        actor = Model(3, 2, (32,), std=3.0)
        actor.squash = True
        config = PPOConfig(entropy=0.0, lr=3e-3, lr_range=(3e-3, 3e-3), critic_lr=5e-4, normalize_rollout=True)
        pull = lambda mean, batch: 10.0 * (mean - batch["label"]).pow(2).sum(-1).mean()
        learner = PPO(env, config, actor=actor, extra_loss=pull)
        for _ in range(30):
            learner.update(env)
        torch.testing.assert_close(actor.dist(obs, config.std_range)[0], label, atol=0.05, rtol=0)
        assert [g["lr"].item() for g in learner.opt.param_groups] == pytest.approx([3e-3, 5e-4])
        assert max(sent).item() <= 1.0  # a std of 3, through tanh
        assert (
            actor.obs_normalizer.count.item() == learner.critic.obs_normalizer.count.item() == 30 * config.horizon * 256
        )


class TestRollout:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Independent PPO gradients use CUDA streams")
    @pytest.mark.parametrize("std", ["global", "state"])
    def test_parallel_gradients_match_serial(self, std: Literal["global", "state"]):
        obs = torch.arange(96, device="cuda", dtype=torch.float32).reshape(32, 3) / 96
        terminated = torch.zeros(32, dtype=torch.bool, device="cuda")

        class Bandit(Env):
            num_envs, device, dt, action_names = 32, "cuda", 0.02, ("x", "y")

            def reset_worlds(self, mask: torch.Tensor):
                pass

            def get_observation(self) -> dict:
                return {"policy": obs, "critic": obs + 0.25}

            def send_action(self, action: torch.Tensor) -> dict:
                return {
                    "reward": -((action - obs[:, :2]) ** 2).sum(1),
                    "terminated": terminated,
                    "truncated": terminated,
                    "rewards": {},
                }

        states = []
        config = PPOConfig(hidden=(16,), horizon=4, epochs=2, minibatches=2, std=std, squash_entropy=std == "state")
        for parallel in (False, True):
            torch.manual_seed(19)
            env = Bandit()
            learner = PPO(env, config)
            assert learner._critic_stream is not None
            if not parallel:
                learner._critic_stream = None
            for _ in range(7):
                learner.update(env)
            states.append((learner.actor.state_dict(), learner.critic.state_dict(), learner.opt.state_dict(),
                           learner.reward, torch.cuda.get_rng_state()))  # fmt: skip
        torch.testing.assert_close(*states, atol=0, rtol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Rollout inference uses a CUDA graph")
    def test_captured_inference_matches_eager(self, monkeypatch: pytest.MonkeyPatch):
        """Graph replay preserves sampled actions, value targets, and the CUDA RNG across rollouts."""
        history = []

        class Bandit(Env):
            num_envs, device, dt, action_names = 32, "cuda", 0.02, ("x", "y")
            age = 0

            def reset_worlds(self, mask: torch.Tensor):
                pass

            def get_observation(self) -> dict:
                obs = torch.full((32, 3), self.age / 10, device="cuda")
                return {"policy": obs, "critic": obs + 0.25}

            def send_action(self, action: torch.Tensor) -> dict:
                self.age += 1
                timeout = torch.full((32,), self.age % 3 == 0, device="cuda")
                return {
                    "reward": -action.square().sum(1),
                    "terminated": torch.zeros_like(timeout),
                    "truncated": timeout,
                    "rewards": {},
                }

        def save(_actor: nn.Module, _critic: nn.Module, _opt: object, _params: list, batch: dict, *_args: object):
            history.append({key: value.clone() for key, value in batch.items()})

        monkeypatch.setattr("robokit.helpers.rl.ppo._update", save)
        runs = []
        for capture in (False, True):
            torch.manual_seed(19)
            history.clear()
            env = Bandit()
            env.scene = {}
            learner = PPO(env, PPOConfig(hidden=(16,), horizon=4, std="state"))
            learner.graph, learner._capture_rollout = None, capture
            for _ in range(3):
                learner.update(env)
            assert (learner._inference is not None) == capture
            runs.append((list(history), torch.cuda.get_rng_state()))
        torch.testing.assert_close(*runs, atol=0, rtol=0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="The env's step is a CUDA graph")
    @pytest.mark.parametrize("in_place", [True, False])
    def test_captured_env_step_matches_eager(self, monkeypatch: pytest.MonkeyPatch, in_place: bool):
        """A captured rollout step equals the eager one; a part that keeps state in new tensors stays eager."""

        class Sim:  # 8 worlds whose q eases toward each command, in place
            def __init__(self):
                self.q, self.ctrl, self.joint_names, self.device = *torch.zeros(2, 8, 1, device="cuda"), ("a",), "cuda"
                self.parts = {}  # no entities or sensors

            def step(self):
                self.q.add_(0.5 * (self.ctrl - self.q))

            def kinematics(self):
                pass

            def get_measurement(self) -> dict:
                return {"q": self.q}

            def send_command(self, q: torch.Tensor):
                self.ctrl.copy_(q)

        class Age(Component):  # steps since each world's reset, kept in place or in new tensors
            def __init__(self, env: Env):
                self.age = torch.zeros(8, device="cuda")

            def value(self, env: Env) -> torch.Tensor:
                return self.age[:, None]

            def step(self, env: Env):
                if in_place:
                    self.age.add_(1)
                else:
                    self.age = self.age + 1

            def reset(self, mask: torch.Tensor):
                self.age.masked_fill_(mask, 0)

        q = lambda env: env.sim.q.clone()  # (not the live tensor, which eager rollouts would keep)
        config = EnvConfig(
            num_envs=8,
            dt=0.1,
            scene=Scene(Sim),
            physics=SimpleNamespace(build=lambda model, nworld, **options: model()),  # makes the fake sim
            devices={"joint": lambda sim: sim},
            actions=Action(lambda env, action: action, device="joint"),
            observations={
                "policy": [Observation(q, noise=0.1, pure=True), Observation(Age.value)],
                "critic": [Observation(q)],
            },
            components={"age": Age},
            rewards={"q": Reward(lambda env: -(env.sim.q[:, 0] ** 2), weight=1.0)},
            terminations={"far": Termination(lambda env: env.sim.q[:, 0].abs() > 1)},
            resets={
                "start": Reset(
                    lambda env, mask: env.sim.q.copy_(torch.where(mask[:, None], torch.rand_like(env.sim.q), env.sim.q))
                )
            },
        )

        def save(_actor: nn.Module, _critic: nn.Module, _opt: object, _params: list, batch: dict, *_args: object):
            history.append({key: value.clone() for key, value in batch.items()})

        monkeypatch.setattr("robokit.helpers.rl.ppo._update", save)
        runs, history = [], []
        for capture in (True, False):
            if not capture:
                monkeypatch.setattr(Env, "rollout_graph", lambda *args: None)
            torch.manual_seed(5)
            history.clear()
            env = Env(config)
            learner = PPO(env, PPOConfig(hidden=(16,), horizon=4))
            learner.graph = None
            for _ in range(4):
                learner.update(env)
            assert (learner._inference.env_step is not None) == (capture and in_place)  # pyright: ignore[reportOptionalMemberAccess]
            runs.append((list(history), torch.cuda.get_rng_state()))
        torch.testing.assert_close(*runs, atol=0, rtol=0)

    def test_optional_labels_can_change_between_updates(self, monkeypatch: pytest.MonkeyPatch):
        """Reused rollout buffers follow the observation keys of each update."""
        obs, f = torch.zeros(4, 2), torch.zeros(4, dtype=torch.bool)
        batches, updates = [], []

        class Bandit(Env):
            num_envs, device, dt, action_names = 4, "cpu", 0.02, ("x",)

            def reset_worlds(self, mask: torch.Tensor):
                pass

            def get_observation(self) -> dict:
                result = {"policy": obs, "critic": obs}
                if len(updates) == 1:
                    result["label"] = obs[:, :1]
                return result

            def send_action(self, action: torch.Tensor) -> dict:
                updates.append(None)
                return {"reward": obs[:, 0], "terminated": f, "truncated": f, "rewards": {}}

        def update(_actor: nn.Module, _critic: nn.Module, _opt: object, _params: list, batch: dict, *_args: object):
            batches.append(batch.get("label"))

        monkeypatch.setattr("robokit.helpers.rl.ppo._update", update)
        env = Bandit()
        env.scene = {}
        learner = PPO(env, PPOConfig(horizon=1))
        for _ in range(3):
            learner.update(env)
        assert batches[0] is batches[2] is None
        torch.testing.assert_close(batches[1], obs[None, :, :1])

    @pytest.mark.regression("#608")
    def test_env_set_by_the_caller(self, monkeypatch: pytest.MonkeyPatch):
        """An env the caller hands over (`learner.env`, `learner.obs`) keeps its episodes: no reset, then a rollout."""
        obs, f, resets = torch.zeros(4, 2), torch.zeros(4, dtype=torch.bool), []

        class Bandit(Env):
            num_envs, device, dt, action_names = 4, "cpu", 0.02, ("x",)

            def reset_worlds(self, mask: torch.Tensor):
                resets.append(bool(mask.any()))

            def get_observation(self) -> dict:
                return {"policy": obs, "critic": obs}

            def send_action(self, action: torch.Tensor) -> dict:
                return {"reward": obs[:, 0], "terminated": f, "truncated": f, "rewards": {}}

        monkeypatch.setattr("robokit.helpers.rl.ppo._update", lambda *_args: None)
        env = Bandit()
        env.scene = {}
        learner = PPO(env, PPOConfig(horizon=2))
        learner.env, learner.obs = env, env.get_observation()  # as `04_sharpa_pen_spin.py` keeps its staggered starts
        learner.update(env)
        assert not any(resets)
        assert learner.it == 1


class TestEvaluate:
    def test_scores_a_deterministic_actor(self):
        """Rewards and metrics average over steps, terminations add up per world, from a reset at the first stage."""
        calls = []
        n, t = 4, [0]
        obs = torch.zeros(n, 3)

        class Counter(Env):
            num_envs, device, dt, action_names, curriculum = n, "cpu", 0.02, ("a", "b"), calls.append

            def reset_worlds(self, mask: torch.Tensor):
                calls.append(mask.tolist())

            def get_observation(self) -> dict:
                return {"policy": obs}

            def send_action(self, action: torch.Tensor) -> dict:
                t[0] += 1
                terminated = torch.tensor([t[0] % 2 == 0, False, False, False])
                rewards = {"step": torch.tensor(float(t[0])), "action": action.mean()}
                return {"reward": torch.zeros(n), "terminated": terminated, "truncated": torch.zeros(n, dtype=torch.bool),
                        "rewards": rewards}  # fmt: skip

        class Quarter(Policy):
            def get_action(self, obs: dict) -> torch.Tensor:
                return obs["policy"][None, :, :2] + 0.25

        score = evaluate(Counter(), Quarter(), {"worlds": lambda: torch.ones(n)}, steps=4)
        assert score == {"step": 2.5, "action": 0.25, "worlds": 1.0, "terminations": 0.5}
        assert calls[:2] == [0, [True] * n]
        assert calls[2:] == [[False] * 4, [True] + [False] * 3] * 2
