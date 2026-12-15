"""Balance a cartpole while moving the center of a foveated camera."""

import math
from dataclasses import replace

import torch
from torch.nn.functional import grid_sample

from robokit.env import Action, Component, Env, Observation, Use
from robokit.sim import MotorDriver, RenderConfig, Sim
from robokit.tasks.classic_control import cartpole_stabilize


class _GazeDriver(MotorDriver):
    """Expose the cart, tilt, and pan as three action axes."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names += ("gaze_tilt", "gaze_pan")


class Gaze(Component):
    """Track the camera's fixation and the pole tip projected around it."""

    def __init__(self, env: Env):
        self.state = torch.zeros((env.num_envs, 4), device=env.device)
        model = env.sim.mjm
        self.pole = model.body("pole").id
        self.camera = model.camera("policy").id
        self.field_radius = math.radians(model.cam_fovy[self.camera]) / 2

    def apply(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Update tilt and pan while sending the cart force to its motor."""
        old = self.state[:, :2]
        move = old + 0.1 * action[:, 1:].clamp(-1, 1)
        new = move / move.norm(dim=1, keepdim=True).clamp_min(1)
        self.state[:, 2:].copy_((new - old) / env.dt)
        old.copy_(new)
        return action[:, :1]

    def reset(self, mask: torch.Tensor):
        """Return the selected worlds to zero tilt, pan, and gaze velocity."""
        self.state.masked_fill_(mask[:, None], 0)

    def observe(self, env: Env) -> torch.Tensor:
        """Tilt, pan and their velocities in field radii and field radii per second."""
        return self.state.clone()

    def oracle(self, env: Env) -> torch.Tensor:
        """Return tilt and pan commands toward the pole tip and whether it is visible."""
        data = env.sim.data.torch
        tip = data.xpos[:, self.pole] + data.xmat[:, self.pole, :, 2]
        offset = tip - data.cam_xpos[:, self.camera]
        axes = data.cam_xmat[:, self.camera]
        right, up, back = torch.einsum("bi,bij->bj", offset, axes).float().unbind(dim=1)
        forward = -back
        tilt = torch.atan2(up, torch.hypot(right, forward))
        pan = torch.atan2(-right, forward)
        desired = torch.stack((tilt, pan), dim=1) / self.field_radius
        visible = (forward * math.tan(self.field_radius) >= torch.maximum(up.abs(), right.abs())) & (
            desired.norm(dim=1) <= 1
        )
        command = ((desired - self.state[:, :2]) / 0.1).clamp(-1, 1)
        return torch.cat((command * visible[:, None], visible[:, None]), dim=1)


class Retina(Component):
    """Sample an angularly warped image around the current optical fixation and stack two frames."""

    def __init__(self, env: Env, gaze: Gaze, depth: bool = False):
        self.camera = env.cameras["camera"]
        self.gaze = gaze
        self.depth = depth
        self.field_radius = gaze.field_radius
        self.history = torch.zeros((env.num_envs, 2, 1 if depth else 3, 32, 32), device=env.device)
        centers = (torch.arange(32, device=env.device) + 0.5) / 16 - 1
        vertical, horizontal = torch.meshgrid(centers, centers, indexing="ij")
        radius = torch.hypot(horizontal, vertical)
        central_angle = math.radians(0.591)
        eccentricity = central_angle * torch.expm1(math.log1p(self.field_radius / central_angle) * radius)
        spread = eccentricity.sin() / radius
        self.retinal_geometry = horizontal * spread, vertical * spread, eccentricity.cos(), radius <= 1

    def frame(self) -> torch.Tensor:
        """Project retinal rays onto the rendered pinhole image and fill off-sensor samples with zero."""
        rgb = self.camera.render()
        if self.depth:
            image = torch.nan_to_num(self.camera.depth, nan=0, posinf=0, neginf=0)[:, None].to(self.history)
        else:
            image = rgb.movedim(-1, 1).to(self.history) / 255
        tilt, pan = (self.gaze.state[:, :2, None, None] * self.field_radius).unbind(dim=1)
        x, y, z, disk = self.retinal_geometry
        down = y * tilt.cos() - z * tilt.sin()
        pitched = y * tilt.sin() + z * tilt.cos()
        right = x * pan.cos() - pitched * pan.sin()
        forward = x * pan.sin() + pitched * pan.cos()
        projection = torch.stack((right, down), dim=-1) / (forward[..., None] * math.tan(self.field_radius))
        valid = disk & (forward > 0) & (projection.abs().amax(dim=-1) <= 1)
        frame = grid_sample(image, projection, mode="nearest" if self.depth else "bilinear", align_corners=False)
        frame = frame.masked_fill(~valid[:, None], 0)
        return frame if self.depth else frame - frame.mean(dim=(2, 3), keepdim=True)

    def reset(self, mask: torch.Tensor):
        """Fill both history slots with the new frame in reset worlds."""
        if mask.any():
            self.history.copy_(torch.where(mask[:, None, None, None, None], self.frame()[:, None], self.history))

    def step(self, env: Env):
        """Read the current gaze and append its new image."""
        self.history[:, 0].copy_(self.history[:, 1])
        self.history[:, 1].copy_(self.frame())

    def frames(self, env: Env) -> torch.Tensor:
        """Return the two retinal frames in chronological order."""
        return self.history.flatten(1, 2).clone()


OBSERVATIONS = {
    "policy": [Observation(Retina.frames, pure=True)],
    "critic": [Observation(cartpole_stabilize.joint_state, pure=True)],
    "gaze": [Observation(Gaze.observe, pure=True)],
    "oracle": [Observation(Gaze.oracle, pure=True)],
}

RGB = replace(
    cartpole_stabilize.RGB,
    cameras={
        "camera": RenderConfig("policy", (96, 96), options={"mujoco": {"background_color": (0.93, 0.93, 0.93, 1.0)}})
    },
    devices={"motor": _GazeDriver},
    actions=Action(Gaze.apply, device="motor"),
    observations=OBSERVATIONS,
    components={"joints": cartpole_stabilize.JointReset, "gaze": Gaze, "retina": Retina},
)
DEPTH = replace(
    RGB,
    cameras=cartpole_stabilize.DEPTH.cameras,
    components={"joints": cartpole_stabilize.JointReset, "gaze": Gaze, "retina": Use(Retina, depth=True)},
)


__all__ = ["DEPTH", "RGB"]
