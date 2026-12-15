"""Runtime and numerical parity of the classical-control tasks on MuJoCo and MuJoCo Warp."""

import importlib
import os
from dataclasses import replace
from typing import Callable, Optional

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytestmark = pytest.mark.torch

from robokit.env import Build, Env, EnvConfig, Scene, Use  # noqa: E402
from robokit.tasks.classic_control import cartpole  # noqa: E402


DOMAINS = (
    "acrobot",
    "ball_in_cup",
    "cartpole",
    "cheetah",
    "finger",
    "fish",
    "hopper",
    "humanoid",
    "pendulum",
    "point_mass",
    "reacher",
    "swimmer",
    "walker",
)
TASKS = [
    (domain, name)
    for domain in DOMAINS
    for name, config in vars(importlib.import_module(f"robokit.tasks.classic_control.{domain}")).items()
    if isinstance(config, EnvConfig)
]


def _load(domain: str, name: str, num_envs: int, device: Optional[str], seed: Optional[int] = None) -> EnvConfig:
    """Config `name` of `domain` in `num_envs` worlds on `device`, its first reset seeded, as `02_train.py` loads it."""
    config = getattr(importlib.import_module(f"robokit.tasks.classic_control.{domain}"), name)
    scene, joints = config.scene, config.components["joints"]  # a `Build` or a bare builder, a `Use` or a bare class
    fn: Callable[..., Scene] = scene.fn if isinstance(scene, Build) else scene
    params = scene.params if isinstance(scene, Build) else {}
    joints = joints if isinstance(joints, Use) else Use(joints)
    return replace(
        config,
        num_envs=num_envs,
        scene=Build(fn, **params, device=device),
        components={**config.components, "joints": Use(joints.cls, **joints.params, seed=seed)},
    )


class TestClassicControl:
    @pytest.mark.regression("#547")
    def test_native_mujoco_multiple_worlds_without_cuda(self, monkeypatch: pytest.MonkeyPatch):
        """An unspecified device keeps a native MuJoCo batch runnable on a CPU-only host."""
        import warp as wp

        pytest.importorskip("mujoco_warp")
        monkeypatch.setattr(wp, "is_cuda_available", lambda: False)
        env = Env(replace(cartpole.SWINGUP, num_envs=2, physics="mujoco"))
        try:
            assert env.device.type == "cpu"
            env.reset(seed=0)
            qpos = env.sim.data.torch.qpos.clone()
            env.step(torch.ones((2, 1)))
            assert (env.sim.data.torch.qpos != qpos).any(dim=1).all()
        finally:
            env.close()

    def test_warp_cartpole_limits_use_the_full_constraint(self):
        """The tighter buffer still solves an active slider limit at either end of the rail."""
        pytest.importorskip("mujoco_warp")
        from robokit.sim import build_sim

        device = os.environ.get("ROBOKIT_DMC_TEST_DEVICE", "cpu")
        env = Env(_load("cartpole", "SWINGUP", 2, device, seed=17))
        warp = env.sim
        reference = build_sim(warp.mjm, "mjwarp", nworld=2, device=device, substeps=warp.substeps)
        reference.set_torch_stream()
        for field in ("qpos", "qvel", "ctrl", "qacc_warmstart"):
            getattr(reference.data.torch, field).copy_(getattr(warp.data.torch, field))
        for sim in (warp, reference):
            sim.data.torch.qpos[:, 0] = torch.tensor([-1.81, 1.81], device=device)
            sim.data.torch.qvel[:, 0] = torch.tensor([-0.5, 0.5], device=device)
            sim.forward()
        assert warp.data.torch.nefc.tolist() == reference.data.torch.nefc.tolist() == [1, 1]
        for _ in range(8):
            for sim in (warp, reference):
                sim.step()
            for field in ("qpos", "qvel", "qfrc_constraint"):
                torch.testing.assert_close(getattr(warp.data.torch, field), getattr(reference.data.torch, field))
        env.close()

    @pytest.mark.parametrize(("domain", "name"), TASKS)
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_runtime(self, domain: str, name: str, physics: str):
        """Seeded resets repeat, fresh resets differ, and a masked reset preserves the other worlds."""
        native = physics == "mujoco"
        device = os.environ.get("ROBOKIT_DMC_TEST_DEVICE", "cpu")
        if not native or device != "cpu":
            pytest.importorskip("mujoco_warp")
        env = Env(replace(_load(domain, name, 1 if native else 3, device), physics=physics))
        state = env.reset(seed=17)[0]["policy"].clone()
        torch.testing.assert_close(env.reset(seed=17)[0]["policy"], state)
        fresh = env.reset()[0]["policy"].clone()
        assert not torch.equal(fresh, state)
        obs, reward, terminated, truncated, _ = env.step(torch.full((env.num_envs, len(env.action_names)), 0.12))
        assert torch.isfinite(reward).all()
        assert not (terminated | truncated).any()
        assert torch.isfinite(obs["policy"]).all()
        before = obs["policy"].clone()
        state = env.sim.data.torch.qpos.clone()
        after = env.reset(options={"reset_mask": np.arange(env.num_envs) == 0})[0]["policy"]
        assert not torch.equal(after[0], before[0])
        torch.testing.assert_close(env.sim.data.torch.qpos[1:], state[1:], atol=0, rtol=0)
        torch.testing.assert_close(after[1:], before[1:], atol=0, rtol=0)
        action = torch.full((env.num_envs, len(env.action_names)), 0.12)
        env.reset(seed=17)
        expected = []
        for _ in range(3):
            obs, reward, terminated, timeout, _ = env.step(action)
            expected.append((obs, reward, terminated | timeout, timeout))
        env.reset(seed=17)
        actual = [env._rollout_step(action, reset=False) for _ in range(2)]
        obs, reward, terminated, timeout, _ = env.step(action)
        actual.append((obs, reward, terminated | timeout, timeout))
        torch.testing.assert_close(actual, expected)
        env.close()
