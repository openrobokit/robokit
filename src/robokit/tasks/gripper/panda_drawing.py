"""Draw with a rigid marker on a Panda arm, freehand or following a closed outline."""

import math
from dataclasses import replace
from typing import Optional, Sequence

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, SimDriver, mjcf_scene


HOME = (0, math.pi / 8, 0, -5 * math.pi / 8, 0, 3 * math.pi / 4, math.pi / 4)
"""The arm's start."""


def build_scene(
    *,
    outline: Optional[Sequence[Sequence[float]]] = None,
    steps: int = 1000,
    device: Optional[str] = None,
) -> Scene:
    """A marker-equipped Panda, a canvas, `steps` paint marks and the outline (vertices: custom numeric `outline`)."""
    from robokit.assets.robots.arms.franka_panda import ARM_URDF_PATH

    robot = mjcf_scene.build_robot_spec(ARM_URDF_PATH, prefix="robot/")
    for mesh in robot.meshes:
        mesh.file = str(ARM_URDF_PATH.parent / mesh.file)
    for body in robot.bodies[1:]:
        body.gravcomp = 1
    flange = robot.body("robot/panda_link8")
    marker = flange.add_body(name="tip", pos=(0, 0, 0.15), quat=(math.cos(math.pi / 8), 0, 0, -math.sin(math.pi / 8)))
    marker.add_site(name="tip", size=(0.002, 0, 0), group=5)
    flange.add_geom(
        name="marker", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0.025, 0, 0, 0.147),
        size=(0.006, 0, 0), rgba=(0.25, 0.06, 0.1, 1), density=1400,
    )  # fmt: skip
    spec = mjcf_scene.build_scene_spec([(robot, (-0.615, 0, 0, 1, 0, 0, 0))], timestep=0.01)
    for i in range(1, 8):
        name = f"robot/panda_joint{i}"
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=1000, kv=100)
        actuator.forcerange = (-100, 100)
    world = spec.worldbody
    world.add_geom(
        name="canvas", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(-0.1, 0, 0.01),
        size=(0.4, 0.6, 0.01), rgba=(1, 1, 0.98, 1),
    )  # fmt: skip
    world.add_camera(name="policy", pos=(0.3, 0, 0.8), xyaxes=(0, 1, 0, -0.7, 0, 0.3), fovy=math.degrees(1.2))
    vertices = np.empty((0, 2)) if outline is None else np.asarray(outline, dtype=float)
    edges = np.roll(vertices, -1, axis=0) - vertices
    if len(vertices):
        spec.add_numeric(name="outline", data=vertices.ravel())
        goal = world.add_body(name="outline", mocap=True, pos=(-0.1, -0.1, 0.01))
        for start, edge in zip(vertices, edges):
            xy = start + 0.5 * edge
            yaw = math.atan2(edge[1], edge[0])
            q_wxyz = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
            goal.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX, pos=(*xy, 0.01), size=(np.linalg.norm(edge) / 2, 0.005, 0.0005),
                quat=q_wxyz, rgba=(0.06, 0.06, 0.06, 1), contype=0, conaffinity=0,
            )  # fmt: skip
    for i in range(steps):
        dot = world.add_body(name=f"mark_{i}", mocap=True, pos=(0, 0, -0.003))
        dot.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(0.01, 0.0015, 0), rgba=(0.8, 0.2, 0.2, 1),
            contype=0, conaffinity=0,
        )  # fmt: skip
    model = mjcf_scene.compile_with_lighting(spec)
    return Scene(model, device=device, cpu_state=True, step_refresh=True)


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    return env.component(Drawing).home.expand_as(q)


def position_target(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Move each Panda joint's position target by up to 0.1 radians."""
    return env.sim.data.torch.qpos + 0.1 * action


class Drawing(Component):
    """Track the paint laid down per world and which sections of the outline (within `tolerance` m) it covers."""

    def __init__(self, env: Env, tolerance: float = 0.025):
        self.sim, self.tolerance = env.sim, tolerance
        self.data = data = env.sim.data.torch
        mjm, q = env.sim.mjm, data.qpos
        has_outline = any(mjm.numeric(i).name == "outline" for i in range(mjm.nnumeric))
        outline = mjm.numeric("outline").data.reshape(-1, 2) if has_outline else np.empty((0, 2))
        edges = np.roll(outline, -1, axis=0) - outline
        segments = outline[:, None] + (np.arange(51) / 51)[None, :, None] * edges[:, None]
        self.outline, self.samples = q.new_tensor(outline), q.new_tensor(segments.reshape(-1, 2))
        """The outline's vertices and 51 points along each of its edges, about the origin."""
        self.home = q.new_tensor(HOME)
        n, samples, vertices = env.num_envs, self.samples, self.outline
        self.worlds = torch.arange(n, device=q.device)
        self.points = q.new_zeros((n, len(samples), 2))
        self.vertices = q.new_full((n, len(vertices), 3), 0.02)
        self.covered = torch.zeros((n, len(samples)), dtype=torch.bool, device=q.device)
        self.off_outline = torch.zeros(n, dtype=torch.bool, device=q.device)
        self.has_outline = bool(len(samples))
        self.mark_count = mjm.nmocap - int(self.has_outline)

    def reset(self, mask: torch.Tensor):
        data = self.data
        if self.has_outline:
            n = data.qpos.shape[0]
            draw = torch.rand((n, 3), dtype=data.qpos.dtype, device=data.qpos.device)
            theta = draw[:, 2] * (2 * math.pi)
            s, c, translation = theta.sin(), theta.cos(), 0.02 * draw[:, :2] - 0.1
            R = torch.stack([c, s, -s, c], dim=1).reshape(n, 2, 2)
            self.points.copy_(torch.where(mask[:, None, None], self.samples @ R + translation[:, None], self.points))
            xy = self.vertices[:, :, :2]
            xy.copy_(torch.where(mask[:, None, None], self.outline @ R + translation[:, None], xy))
            goal, rotation = data.mocap_pos[:, 0], data.mocap_quat[:, 0]
            goal[:, :2].copy_(torch.where(mask[:, None], translation, goal[:, :2]))
            rotation[:, 0].copy_(torch.where(mask, (theta / 2).cos(), rotation[:, 0]))
            rotation[:, 3].copy_(torch.where(mask, (theta / 2).sin(), rotation[:, 3]))
            self.covered.masked_fill_(mask[:, None], False)
            self.off_outline.masked_fill_(mask, False)
        data.mocap_pos[:, int(self.has_outline) :, 2].masked_fill_(mask[:, None], -0.003)
        self.sim.kinematics()

    def step(self, env: Env):
        p = self.data.xpos[:, self.sim.mjm.body("tip").id]
        drawing = (p[:, 2] < 0.028) & ((p[:, 0] + 0.1).abs() < 0.4) & (p[:, 1].abs() < 0.6)
        if self.has_outline:
            hits = (self.points - p[:, None, :2]).square().sum(2) < self.tolerance**2
            self.covered.logical_or_(drawing[:, None] & hits)
            self.off_outline.logical_or_(drawing & ~hits.any(1))
        marks = self.data.mocap_pos
        slot = (env.steps - 1).clamp(0, self.mark_count - 1) + int(self.has_outline)
        marks[self.worlds, slot, :2] = p[:, :2]
        marks[self.worlds, slot, 2] = torch.where(drawing, 0.0215, -0.003).to(marks.dtype)
        env.sim.kinematics()

    def score(self, env: Env) -> torch.Tensor:
        """Reward completion of the requested outline."""
        return self.complete(env).float()

    def complete(self, env: Env) -> torch.Tensor:
        """Each world has covered the whole outline with no strokes outside the tolerance."""
        return (self.covered.all(1) & ~self.off_outline) if self.has_outline else self.off_outline


def observe(env: Env) -> torch.Tensor:
    """Read arm joints, marker pose, and any requested outline relative to the marker."""
    drawing = env.component(Drawing)
    data, tcp = env.sim.data.torch, env.sim.mjm.body("tip").id
    p = data.xpos[:, tcp]
    features = (data.qpos, data.qvel, p, data.xquat[:, tcp])
    if drawing.has_outline:
        goal = data.mocap_pos[:, 0]
        features = (*features, goal, data.mocap_quat[:, 0], drawing.vertices - p[:, None], goal, drawing.vertices)
    return mdp.pack_observation(env.num_envs, *features)


FREE_DRAW = EnvConfig(
    num_envs=256,
    dt=0.05,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(position_target, device="arm", clip=1),
    observations={"policy": [Observation(observe, pure=True)], "critic": [Observation(observe, pure=True)]},
    components={"drawing": Drawing, "joint_state": Use(mdp.SampleJointState, positions=_positions)},
    rewards={"drawing": Reward(Drawing.score, weight=20)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
DRAW_TRIANGLE = replace(
    FREE_DRAW,
    scene=Build(build_scene, outline=((0.15, 0.0866025), (-0.15, 0.0866025), (0.0, -0.173205)), steps=300),
    terminations={"timeout": Termination.after_steps(300), "success": Termination(Drawing.complete)},
)
DRAW_OUTLINE = replace(
    DRAW_TRIANGLE,
    scene=Build(
        build_scene, outline=((-0.10, -0.09), (0.10, -0.09), (0.10, 0.05), (0.0, 0.12), (-0.10, 0.05)), steps=500
    ),
    components={**DRAW_TRIANGLE.components, "drawing": Use(Drawing, tolerance=0.1)},
    terminations={**DRAW_TRIANGLE.terminations, "timeout": Termination.after_steps(500)},
)

FREE_DRAW_RGB = replace(
    FREE_DRAW,
    cameras={"camera": RenderConfig("policy", (320, 240))},
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(observe, pure=True)]},
)
DRAW_TRIANGLE_RGB = replace(DRAW_TRIANGLE, cameras=FREE_DRAW_RGB.cameras, observations=FREE_DRAW_RGB.observations)
