"""Cart-pole stabilization from randomized upright states with joint or camera observations."""

import math
from dataclasses import replace
from typing import Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, RenderConfig, mjcf_scene


def build_scene(
    *,
    camera: bool = False,
    double: bool = False,
    angle_limit: Optional[float] = None,
    cpu_state: bool = True,
    device: Optional[str] = None,
) -> Scene:
    """Build the cart, one-meter pole, and optional side camera; the MJCF also holds `JointReset`'s pole angle."""
    spec = mjcf_scene.procedural_spec("cartpole_stabilize", 1 / 120, disabled=("contact",))
    world = spec.worldbody
    world.add_light(pos=(-3, 0, 5), dir=(1, 0, -1))
    world.add_geom(
        name="rail", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, 2), size=(0.015, 4, 0.03), rgba=(0.27, 0.31, 0.37, 1)
    )
    cart = world.add_body(name="cart", pos=(0, 0, 2))
    cart.add_joint(
        name="rail_translation",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=(0, 1, 0),
        limited=mujoco.mjtLimited.mjLIMITED_TRUE,
        range=(-4, 4),
    )
    mjcf_scene.motor(spec, "cart_force", "rail_translation", gear=100, limits=(-4, 4))
    cart.add_geom(
        name="cart", type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.1, 0.125, 0.1), mass=1, rgba=(0.15, 0.45, 0.75, 1)
    )
    pole = cart.add_body(name="pole", pos=(0.12, 0, 0))
    pole.add_joint(name="pole_rotation", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(1, 0, 0))
    pole.add_geom(
        name="pole",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0, 0, 0.47),
        size=(0.02, 0.03, 0.5),
        mass=1,
        rgba=(0.94, 0.48, 0.16, 1),
    )
    if double:
        extension = pole.add_body(name="extension", pos=(0.04, 0, 0.94))
        extension.add_joint(name="extension_rotation", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(1, 0, 0), armature=0.05)
        extension.add_geom(
            name="extension",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(0, 0, 0.47),
            size=(0.02, 0.03, 0.5),
            mass=1,
            rgba=(0.97, 0.72, 0.20, 1),
        )
        mjcf_scene.motor(spec, "extension_torque", "extension_rotation", gear=50, limits=(-8, 8))
    if camera:
        world.add_camera(
            name="policy", pos=(-5, 0, 2), xyaxes=(0, -1, 0, 0, 0, 1), fovy=math.degrees(2 * math.atan(20.955 / 48))
        )
    angle = math.pi / (8 if camera else 4) if angle_limit is None else angle_limit
    spec.add_numeric(name="cartpole_stabilize/reset_angle", data=[angle])
    model = mjcf_scene.compile_with_lighting(spec)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.dof_damping[0] = 10.0
    model.vis.map.znear = 0.1 / model.stat.extent
    model.vis.map.zfar = 20.0 / model.stat.extent
    return Scene(
        model, torch_stream=True, step_refresh="kinematics", compact_contacts=True, cpu_state=cpu_state, device=device
    )


def joint_state(env: Env) -> torch.Tensor:
    """Rail position, pole angle, rail velocity, and pole angular velocity."""
    data = env.sim.data.torch
    return torch.cat((data.qpos, data.qvel), dim=1).float()


def rail_exit(env: Env) -> torch.Tensor:
    """End episodes where the cart has moved more than three meters from the center."""
    return env.sim.data.torch.qpos[:, 0].abs() > 3.0


def balance_score(env: Env) -> torch.Tensor:
    """Reward survival and a stationary upright pole."""
    data = env.sim.data.torch
    angle = (data.qpos[:, 1] + math.pi).remainder(math.tau) - math.pi
    speed = data.qvel.abs()
    return 1.0 - 3.0 * env.terminated - angle.square() - 0.01 * speed[:, 0] - 0.005 * speed[:, 1]


class JointReset(Component):
    """Joint positions and velocities uniform about upright and still, the pole angle's half-range the MJCF's."""

    def __init__(self, env: Env):
        mjm, q = env.sim.mjm, env.sim.data.torch.qpos
        angle = float(mjm.numeric("cartpole_stabilize/reset_angle").data[0])
        double = mjm.njnt == 3  # the extension's hinge too
        q_span, v_span = ((0, angle, angle), (0, 0, 0)) if double else ((1, angle), (0.5, math.pi / 4))
        self.spans = (q.new_tensor(q_span), q.new_tensor(v_span))
        """The joint position and velocity half-ranges."""

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset the worlds `mask` marks."""
        mdp.reset_sim(env, mask)
        q_span, v_span = self.spans
        data = env.sim.data.torch
        mask = mask[:, None]
        data.qpos.copy_(torch.where(mask, q_span * (2 * torch.rand_like(data.qpos) - 1), data.qpos))
        data.qvel.copy_(torch.where(mask, v_span * (2 * torch.rand_like(data.qvel) - 1), data.qvel))
        env.sim.forward()


class CameraFrames(Component):
    """Two side-view frames, oldest first, refreshed after each physics step and reset."""

    def __init__(self, env: Env, depth: bool = False):
        self.camera = env.cameras["camera"]
        self.depth = depth
        self.current = torch.zeros((env.num_envs, 1 if depth else 3, 96, 96), device=env.device)
        self.previous = torch.zeros_like(self.current)

    def _frame(self) -> torch.Tensor:
        rgb = self.camera.render()
        if self.depth:
            return torch.nan_to_num(self.camera.depth, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1)
        image = rgb.movedim(-1, 1).float() / 255
        return image - image.mean(dim=(2, 3), keepdim=True)

    def reset(self, mask: torch.Tensor):
        """Repeat the initial frame in both history slots of each reset world."""
        if mask.any():
            frame = self._frame().to(self.current)
            selected = mask[:, None, None, None]
            self.current.copy_(torch.where(selected, frame, self.current))
            self.previous.copy_(torch.where(selected, frame, self.previous))

    def step(self, env: Env):
        """Advance both frames after a simulation step."""
        self.previous.copy_(self.current)
        self.current.copy_(self._frame())

    def frames(self, env: Env) -> torch.Tensor:
        """The previous and the current frame, joined on the channel axis."""
        return torch.cat((self.previous, self.current), dim=1)


STATE = EnvConfig(
    num_envs=4096,
    dt=1 / 60,
    scene=build_scene,
    devices={"motor": MotorDriver},
    actions=Action(mdp.raw_action, device="motor"),
    observations={"policy": [Observation(joint_state, pure=True)], "critic": [Observation(joint_state, pure=True)]},
    rewards={"balance": Reward(balance_score, weight=1)},
    terminations={"rail": Termination(rail_exit), "timeout": Termination.after_steps(300)},
    components={"joints": JointReset},
    resets={"joints": Reset(JointReset.sample)},
    reset_kinematics=False,
)

RGB = replace(
    STATE,
    num_envs=512,
    scene=Build(build_scene, camera=True),
    cameras={"camera": RenderConfig("policy", (96, 96))},
    observations={"policy": [Observation(CameraFrames.frames)], "critic": [Observation(joint_state, pure=True)]},
    components={"joints": JointReset, "frames": CameraFrames},
)
DEPTH = replace(
    RGB,
    cameras={"camera": RenderConfig("policy", (96, 96), depth=True)},
    components={"joints": JointReset, "frames": Use(CameraFrames, depth=True)},
)


def cart_observation(env: Env) -> torch.Tensor:
    """Cart position and speed followed by the first link's angle and speed."""
    data = env.sim.data.torch
    q, v = data.qpos, data.qvel
    angle = (q[:, 1] + math.pi).remainder(math.tau) - math.pi
    return torch.stack((q[:, 0], v[:, 0], angle, v[:, 1]), dim=1).float()


def extension_observation(env: Env) -> torch.Tensor:
    """The extension's world angle, hinge angle, and hinge speed."""
    data = env.sim.data.torch
    angles = (data.qpos[:, 1:] + math.pi).remainder(math.tau) - math.pi
    return torch.stack((angles.sum(dim=1), angles[:, 1], data.qvel[:, 2]), dim=1).float()


def _fallen(env: Env) -> torch.Tensor:
    return rail_exit(env) | (env.sim.data.torch.qpos[:, 1].abs() > math.pi / 2)


def _upright(env: Env) -> torch.Tensor:
    angles = env.sim.data.torch.qpos[:, 1:]
    both = torch.stack((angles[:, 0], angles.sum(dim=1)), dim=1)
    return (((both + math.pi).remainder(math.tau) - math.pi).abs() <= math.pi / 12).all(dim=1)


def team_score(env: Env) -> torch.Tensor:
    """Reward joint balance, slow motion, and low effort from both controllers."""
    data = env.sim.data.torch
    angles, speed = data.qpos[:, 1:], data.qvel
    vertical = angles[:, 0].cos() + angles.sum(dim=1).cos()
    motion = speed[:, 0].abs() + speed[:, 1].abs() + (speed[:, 1] + speed[:, 2]).abs()
    return 1.0 - 3.0 * env.terminated + vertical + _upright(env) - 0.01 * (motion + env.action.square().sum(dim=1))


class SustainedBalance(Component):
    """Mark episodes that reach timeout after a second upright."""

    def __init__(self, env: Env):
        self.steps = torch.zeros_like(env.steps)
        self.required = round(1.0 / env.dt)

    def step(self, env: Env):
        """Count consecutive steps with both links upright."""
        self.steps.copy_(torch.where(_upright(env), self.steps + 1, 0))

    def reset(self, mask: torch.Tensor):
        """Clear the count in reset worlds."""
        self.steps.masked_fill_(mask, 0)

    def success(self, env: Env) -> torch.Tensor:
        """1 where the episode timed out after a second upright, else 0."""
        return (env.truncated & (self.steps >= self.required)).float()


DOUBLE = replace(
    STATE,
    scene=Build(build_scene, double=True),
    observations={
        "cart": [Observation(cart_observation, pure=True)],
        "extension": [Observation(extension_observation, pure=True)],
        "policy": [Observation(cart_observation, pure=True), Observation(extension_observation, pure=True)],
        "critic": [Observation(joint_state, pure=True)],
    },
    components={"joints": JointReset, "success": SustainedBalance},
    rewards={"balance": Reward(team_score, weight=1), "success": Reward(SustainedBalance.success, weight=0)},
    terminations={"fall": Termination(_fallen), "timeout": Termination.after_steps(299)},
)
