"""Balance a cartpole from three grayscale images of the fixed RGB camera."""

from dataclasses import replace
from typing import Optional

import torch
from mujoco import mjtDisableBit, mjtEnableBit, mjtIntegrator  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Build, Component, Env, Observation, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, mjcf_scene
from robokit.tasks.classic_control import cartpole


def build_scene(*, device: Optional[str] = None, euler: bool = False) -> Scene:
    """Build the single-pole scene with its fixed camera."""
    spec = cartpole.build_spec(1)
    model = mjcf_scene.compile_with_lighting(spec) if euler else spec.compile()
    model.opt.enableflags &= ~int(mjtEnableBit.mjENBL_ENERGY)
    if euler:
        model.opt.integrator = mjtIntegrator.mjINT_EULER
        model.opt.iterations, model.opt.ls_iterations = 1, 4
        model.opt.disableflags |= mjtDisableBit.mjDSBL_EULERDAMP
    else:
        model.geom_matid.fill(-1)

    return Scene(
        model, torch_stream=True, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics"
    )


class Frames(Component):
    """Stack the camera's last three images in chronological order, with reset images repeated across the stack."""

    def __init__(self, env: Env):
        self.env = env
        self.history = torch.zeros((env.num_envs, 3, 64, 64), device=env.device)

    def frame(self) -> torch.Tensor:
        """Read the latest image as grayscale centered on zero."""
        rgb = mdp.rgb(self.env).to(dtype=torch.float32, device=self.history.device)
        return rgb.sum(dim=-1).mul_(1 / 765).sub_(0.5)

    def images(self, env: Env) -> torch.Tensor:
        """A stable copy of the frame stack for each rollout step."""
        return self.history.clone()

    def step(self, env: Env):
        self.history.copy_(torch.cat((self.history[:, 1:], self.frame()[:, None]), dim=1))

    def reset(self, mask: torch.Tensor):
        if mask.any():
            self.history.copy_(torch.where(mask[:, None, None, None], self.frame()[:, None], self.history))


def reward(env: Env, control_cost: float = 0.0) -> torch.Tensor:
    """Reward an upright, centered, still pole with an optional motor penalty."""
    q, qd = env.sim.data.torch.qpos, env.sim.data.torch.qvel
    angle_cost = (1 - q[:, 1].cos()).square()
    cost = angle_cost + 0.02 * q[:, 0].square() + 0.01 * qd[:, 0].abs() + 0.005 * qd[:, 1].abs()
    if control_cost:
        cost = cost + control_cost * env.action[:, 0].square()
    return 0.1 - cost


def failed(env: Env) -> torch.Tensor:
    """End an episode at a nonfinite state, beyond the rail, or when the pole tips past horizontal."""
    q, qd = env.sim.data.torch.qpos, env.sim.data.torch.qvel
    return (q[:, 0].abs() > 3) | (q[:, 1].abs() > torch.pi / 2) | ~q.isfinite().all(dim=1) | ~qd.isfinite().all(dim=1)


BALANCE = replace(
    cartpole.BALANCE,
    num_envs=1024,
    dt=0.02,
    scene=build_scene,
    cameras={"camera": RenderConfig("fixed", (64, 64), options={"mujoco": {"use_textures": False}})},
    observations={
        "policy": [Observation(Frames.images, pure=True)],
        "critic": [Observation(Frames.images, pure=True)],
    },
    components={
        "frames": Frames,
        "joints": Use(mdp.SampleJointState, positions=cartpole.balance_positions, velocity=0.01),
    },
    rewards={"balance": Reward(reward, weight=50)},
    terminations={"fall": Termination(failed), "timeout": Termination.after_steps(250)},
    graph_terms=False,  # cartpole's terms replay as CUDA graphs, these stay eager
)
BALANCE_CONTROL_COST = replace(
    BALANCE,
    dt=0.01,
    scene=Build(build_scene, euler=True),
    rewards={"balance": Reward(reward, weight=100, control_cost=0.01)},
)


__all__ = ["BALANCE", "BALANCE_CONTROL_COST"]
