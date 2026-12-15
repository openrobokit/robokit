"""LIBERO's task on a made-up export: a seven-joint arm with two fingers, a cube and a plate the goal sets it on."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp


torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mujoco_warp")
pytestmark = pytest.mark.torch

from robokit.env import Env, Scene  # noqa: E402
from robokit.sim import MjWarpConfig  # noqa: E402
from robokit.tasks.benchmarks import libero  # noqa: E402


def _scene() -> str:
    """The arm (hinges about z and y in turn), its fingers, a plate on the floor and a cube."""
    arm, close = "", ""
    for i in range(7):
        axis = "0 0 1" if i % 2 == 0 else "0 1 0"
        arm += f'<body name="link{i}" pos="0 0 {0.1 if i else 0}"><joint name="joint{i}" axis="{axis}" armature="0.1"/>'
        arm += '<geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.02" contype="0" conaffinity="0"/>'
        close += "</body>"
    fingers = "".join(
        f'<body name="finger{i}" pos="0 {side * 0.02} 0.1"><joint name="finger{i}" type="slide" axis="0 {side} 0"'
        f' range="-0.01 0.04"/><geom type="box" size="0.005 0.005 0.02" contype="0" conaffinity="0"/></body>'
        for i, side in enumerate((1, -1))
    )
    motors = "".join(f'<motor joint="joint{i}" ctrlrange="-80 80"/>' for i in range(7))
    grips = "".join(f'<position joint="finger{i}" ctrlrange="0 0.04" kp="100"/>' for i in range(2))
    return (
        '<mujoco><option timestep="0.002"/><worldbody><light pos="0 0 3"/>'
        '<camera name="agentview" pos="1.5 0 1" xyaxes="0 1 0 -0.5 0 1"/>'
        '<geom name="floor" type="plane" size="2 2 0.1"/>'
        f'<body name="base" pos="-0.4 0 0">{arm}<camera name="robot0_eye_in_hand" pos="0 0 0.1"/>{fingers}{close}'
        '</body><body name="plate" pos="0.3 0 0.01"><geom name="plate" type="box" size="0.08 0.08 0.01"/></body>'
        '<body name="cube" pos="0.3 0 0.04"><freejoint/><geom name="cube" type="box" size="0.02 0.02 0.02"/></body>'
        f"</worldbody><actuator>{motors}{grips}</actuator>"
        '<custom><numeric name="njmax" data="64"/><numeric name="nconmax" data="32"/></custom></mujoco>'
    )


def _export(path: Path) -> Path:
    """A LIBERO export of `_scene`: seed 1 starts the cube on the plate, seed 2 beside it, seed 3 the plate moved."""
    path.mkdir(parents=True)
    (path / "scene.xml").write_text(_scene())
    model = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    plate, cube = model.body("plate").id, model.body("cube").id
    rows = {key: [] for key in libero.STATE}
    for cube_x, plate_x in ((0.3, 0.3), (0.0, 0.3), (0.3, 0.0)):
        model.body_pos[plate, 0] = plate_x
        data = mujoco.MjData(model)
        data.qpos[9:12] = cube_x, 0.0, 0.04
        mujoco.mj_forward(model, data)
        for key in libero.STATE:
            rows[key].append(getattr(data, key).copy())
    resets = {key: np.stack(value) for key, value in rows.items()}
    np.savez(
        path / "resets.npz", seed=np.arange(1, 4), gripper=np.zeros((3, 2)), success=np.zeros(3, bool), **resets,
        **{"index/body_pos": np.array([3 * plate]), "model/body_pos": np.array([[0.3], [0.3], [0.0]])},
    )  # fmt: skip
    goal = {
        "kind": "on_object",
        "body": cube,
        "support": plate,
        "contact": [[model.geom("cube").id], [model.geom("plate").id]],
    }
    task = {
        "mujoco": mujoco.__version__, "mjcf": "complete", "steps": 990, "goals": [goal],
        "qpos": list(range(9)), "dof": list(range(7)), "arm": list(range(7)), "fingers": [7, 8],
        "kp": [50.0] * 7, "kd": [14.142135623730951] * 7, "delta": [0.05] * 7, "gripper_speed": 0.01,
    }  # fmt: skip
    (path / "task.json").write_text(json.dumps(task))
    return path


def _env(tmp_path: Path, **changes) -> Env:
    """The task on the made-up export, without cameras unless `changes` add them."""
    scene = Scene(str(_export(tmp_path / "export") / "scene.xml"), cpu_state=True)
    return Env(dataclasses.replace(libero.GOAL, scene=scene, cameras={}, render=None, **changes))


class TestLibero:
    @pytest.mark.parametrize("physics", ["mujoco", "mjwarp"])
    def test_seeds_goal_and_hold(self, tmp_path: Path, physics: str):
        """Worlds start from consecutive exported seeds, the goal reads contact and poses, held targets hold."""
        fast = {"physics": MjWarpConfig(legacy_boxes=True), "renderer": "mujoco"}
        changes = {"num_envs": 3} if physics == "mujoco" else {"num_envs": 3, **fast}
        env = _env(tmp_path, **changes)
        obs, _ = env.reset(seed=1)
        assert env.component(libero.Seeds).seeds.tolist() == [1, 2, 3]
        held = obs["policy"].clone()
        for _ in range(3):
            obs, _, terminated, truncated, _ = env.step(held)
        assert terminated.tolist() == [True, False, False]  # on the plate; beside it; the plate moved from under it
        assert not truncated.any()
        torch.testing.assert_close(obs["policy"][:, :7], held[:, :7], atol=2e-3, rtol=0)
        plate = wp.to_torch(env.sim.model.body_pos)[:, env.component(libero.Seeds).task["goals"][0]["support"], 0]
        torch.testing.assert_close(plate.cpu(), torch.tensor([0.3, 0.3, 0.0]))
        env.reset(options={"reset_mask": torch.tensor([True, False, False], device=held.device)})
        assert env.component(libero.Seeds).seeds.tolist() == [1, 2, 3]  # world 0 three seeds on, round the export
        with pytest.raises(ValueError, match="seed 7 is not in"):
            env.reset(seed=7)

    def test_native_matches_many_worlds(self, tmp_path: Path):
        """One CPU world, LIBERO's own MjData, steps as MuJoCo Warp's worlds do, to float32."""
        native = _env(tmp_path / "native")
        batch = _env(tmp_path / "batch", num_envs=2, physics=MjWarpConfig(legacy_boxes=True), renderer="mujoco")
        assert native.sim.data.torch.qpos.dtype == torch.float64
        target = torch.tensor([[0.3, -0.2, 0.1, 0.4, 0.0, 0.2, -0.1, 0.0, 0.0]])
        native.reset(seed=1)
        batch.reset(seed=1)
        for _ in range(10):
            native.step(target)
            batch.step(target.repeat(2, 1).to(batch.sim.data.torch.qpos.device))
        torch.testing.assert_close(
            batch.sim.data.torch.qpos[0, :9].cpu(), native.sim.data.torch.qpos[0, :9].float(), atol=1e-3, rtol=0
        )
        moved, wanted = native.sim.data.torch.qpos[0, :7].float(), target[0, :7]
        assert (moved * wanted)[wanted != 0].gt(0).all()  # toward the targets, 0.05 rad a step at most
