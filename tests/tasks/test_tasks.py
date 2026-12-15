"""Every task builds on its fixture models, then resets, steps and scores a few CPU worlds."""

import dataclasses
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pytest


torch = pytest.importorskip("torch")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env, EnvConfig, Use  # noqa: E402
from robokit.tasks.classic_control import cartpole_swingup  # noqa: E402
from robokit.tasks.dex import reorient, supermimic_reorient  # noqa: E402
from robokit.tasks.gripper import aloha_handover, aloha_peg, lift, panda_cabinet, panda_pick, tabletop_cube  # noqa: E402
from robokit.tasks.locomotion import (  # noqa: E402
    g1_lafan1,
    g1_tracking,
    go1_getup,
    go1_handstand,
    h1_gait,
    joystick,
    rough_joystick,
)


WORLDS = 4


def _small(config: EnvConfig) -> Env:
    return Env(dataclasses.replace(config, num_envs=WORLDS))


def _tracking(home: Path) -> Env:
    """G1 tracking on a still, made-up reference motion in `home`, as the real one would be cached."""
    frames, bodies, joints = 20, 64, 29
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (frames, bodies, 1))
    motion = {
        "joint_pos": np.zeros((frames, joints)),
        "joint_vel": np.zeros((frames, joints)),
        "body_quat_w": quats,
        "body_pos_w": np.tile([0.0, 0.0, 0.75], (frames, bodies, 1)),
        "body_lin_vel_w": np.zeros((frames, bodies, 3)),
        "body_ang_vel_w": np.zeros((frames, bodies, 3)),
    }
    (home / "motions").mkdir()
    np.savez(home / "motions" / f"lafan_{g1_tracking.MOTION}.npz", **motion)
    return _small(g1_tracking.G1_TRACKING)


def _clips(home: Path, config: EnvConfig) -> Env:
    """SuperMimic's task on a robot (`H1_CLIPS`, `T1_CLIPS`) tracking 10 s of its standing pose, a CSV in `home`."""
    qpos = config.scene().model.key_qpos[0]
    np.savetxt(home / "still.csv", np.tile(np.r_[qpos[:3], qpos[4:7], qpos[3], qpos[7:]], (301, 1)), delimiter=",")
    return _small(dataclasses.replace(config, components={"clips": Use(g1_lafan1.Clips, motion_dir=str(home))}))


def _supermimic(home: Path, hand: str = "wuji1") -> Env:
    """SuperMimic reorient on `hand`, Wuji Hand 1's GitHub files under a made-up home, where the task caches them."""
    (home / ".robokit" / "assets").mkdir(parents=True)
    hub = Path(__file__).resolve().parents[1] / "fixtures" / "hub"
    (home / ".robokit" / "assets" / "wuji-description").symlink_to(hub / "wuji-description")
    return _small(
        dataclasses.replace(
            supermimic_reorient.SUPERMIMIC_REORIENT, scene=lambda: supermimic_reorient.build_scene(hand=hand)
        )
    )


CASES: Dict[str, Callable[[Path], Env]] = {
    "aloha_handover": lambda _: _small(aloha_handover.ALOHA_HANDOVER),
    "aloha_peg": lambda _: _small(aloha_peg.ALOHA_PEG),
    "cartpole_balance": lambda _: _small(cartpole_swingup.BALANCE),
    "cartpole_swingup": lambda _: _small(cartpole_swingup.SWINGUP),
    "g1_tracking": _tracking,
    "go1_getup": lambda _: _small(go1_getup.GO1_GETUP),
    "go1_handstand": lambda _: _small(go1_handstand.GO1_HANDSTAND),
    "h1_clips": lambda home: _clips(home, g1_lafan1.H1_CLIPS),
    "h1_gait": lambda _: _small(h1_gait.H1_GAIT),
    "joystick_go1": lambda _: _small(joystick.GO1),
    "joystick_g1": lambda _: _small(joystick.G1),
    "reorient": lambda _: _small(reorient.REORIENT),
    "lift": lambda _: _small(lift.LIFT),
    "panda_cabinet": lambda _: _small(panda_cabinet.PANDA_CABINET),
    "panda_pick": lambda _: _small(panda_pick.PANDA_PICK),
    "rough_joystick_go1": lambda _: _small(rough_joystick.GO1),
    "rough_joystick_g1": lambda _: _small(rough_joystick.G1),
    "so101_cube_pick": lambda _: _small(tabletop_cube.SO101_CUBE_PICK),
    "supermimic_reorient": _supermimic,
    "t1_clips": lambda home: _clips(home, g1_lafan1.T1_CLIPS),
    "supermimic_reorient_leap": lambda home: _supermimic(home, "leap"),  # 16 joints: no size is Wuji Hand 1's 20
}


def _check_batch(values: Dict[str, object]):
    """Each tensor holds one finite row per world."""
    for key, value in values.items():
        if isinstance(value, torch.Tensor) and value.dim() > 0 and value.dtype.is_floating_point:
            assert value.shape[0] == WORLDS, key
            assert torch.isfinite(value).all(), key


class TestTasks:
    @pytest.mark.parametrize(
        "name",
        [
            pytest.param(n, marks=pytest.mark.slow)
            if n in {"go1_getup", "joystick_go1", "reorient", "rough_joystick_g1", "rough_joystick_go1"}
            else n
            for n in sorted(CASES)
        ],  # over 2 s on CPU
    )
    def test_resets_steps_and_scores(self, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """Observations and rewards are finite, a row per world; done flags are bools; masked resets spare the rest."""
        monkeypatch.setattr(g1_tracking, "ROBOKIT_HOME", tmp_path)
        monkeypatch.setattr(Path, "home", lambda: tmp_path)  # for the tasks that cache downloads in ~/.robokit
        torch.manual_seed(0)  # random start frames could let a spared world reach the motion's end and restart
        env = CASES[name](tmp_path)
        assert env.dt > 0
        assert env.action_names
        obs, _ = env.reset()
        _check_batch(obs)
        assert env.num_envs == WORLDS
        rng, device = torch.Generator().manual_seed(0), env.sim.data.torch.qpos.device
        for _ in range(3):
            action = torch.rand(WORLDS, len(env.action_names), generator=rng) * 2 - 1
            obs, reward, terminated, truncated, info = env.step(action.to(device))
            _check_batch({**obs, **info, "reward": reward})
        assert reward.shape == (WORLDS,)
        for flags in (terminated, truncated):
            assert flags.shape == (WORLDS,)
            assert flags.dtype == torch.bool
        qpos = env.sim.data.torch.qpos.clone()
        mask = torch.zeros(WORLDS, dtype=torch.bool, device=device)
        mask[0] = True
        _check_batch(env.reset(options={"reset_mask": mask})[0])
        torch.testing.assert_close(env.sim.data.torch.qpos[1:], qpos[1:])  # the unmasked worlds keep their state
