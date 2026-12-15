"""Goal-conditioned tabletop manipulation for the Franka Panda."""

import math
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Dict, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import Entity, RenderConfig, Sim, SimDriver, mjcf_scene
from robokit.xform.utils import look_at_rotation


DT = 0.05
CUBE_HALF_SIZE = 0.02
BASE = (-0.615, 0, 0, 1, 0, 0, 0)
"""The Panda's base pose but in `roll`."""


class _Geometry:
    """Default prop dimensions and scene groups."""

    BALL_RADIUS = 0.035
    BIN_BOTTOM_HALF_HEIGHT = 0.0025
    PEG_HALF_LENGTH, PEG_HALF_WIDTH = 0.12, 0.025
    STACK_TASKS = ("stack", "pyramid")
    NO_GOAL_BODY = (*STACK_TASKS, "stand_peg", "hook", "insert")
    OBJECT: ClassVar[Dict[str, str]] = {"roll": "ball", "bin": "ball", "stand_peg": "peg", "insert": "peg"}  # or cube


class PandaDriver(SimDriver):
    """Use one policy command for the hand's two finger joints."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = tuple(name for i, name in enumerate(self.joint_names) if i % 9 != 8)

    def send_command(self, q: torch.Tensor):
        arms = q.view(q.shape[0], -1, 8)
        super().send_command(torch.cat((arms, arms[..., -1:]), dim=-1).flatten(1))

    def get_measurement(self) -> Dict[str, torch.Tensor]:
        """Read the policy-controlled joints and one measured finger position per hand."""
        result = super().get_measurement()
        q = result["q"]
        result["q"] = q.view(q.shape[0], -1, 9)[..., :8].flatten(1)
        return result


def table_spec(robots: Sequence[Tuple[mujoco.MjSpec, Sequence[float]]]) -> mujoco.MjSpec:
    """The robots at their base poses, a lowered floor and the wooden table."""
    scene = mjcf_scene.build_scene_spec(robots, timestep=DT / 5)
    scene.geom("floor").pos[2] = -0.92
    scene.worldbody.add_geom(
        name="table",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(-0.12, 0, -0.025),
        size=(0.6045, 1.209, 0.025),
        rgba=(0.55, 0.36, 0.22, 1),
        friction=(0.5, 0.005, 0.0001),
    )
    return scene


def add_panda_drives(scene: mujoco.MjSpec, prefix: str = "", fingers: bool = True):
    """Add stiff position drives to a Panda's arm joints and, with `fingers`, its finger joints."""
    joints = [scene.joint(f"{prefix}panda_joint{i}") for i in range(1, 8)]
    if fingers:
        joints.extend(scene.joint(f"{prefix}panda_finger_joint{i}") for i in (1, 2))
    for i, joint in enumerate(joints):
        joint.damping[0] = 0
        drive = scene.add_actuator(
            name=joint.name + "_drive",
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrllimited=True,
            ctrlrange=joint.range if i < 7 else (-0.01, 0.04),
            forcelimited=True,
            forcerange=(-100, 100),
        )
        drive.set_to_position(kp=1000, kv=100)


def _insertion_sizes() -> torch.Tensor:
    """16 seeded pegs' half length and half width and their holes' offsets `(16, 4)`, a scene each."""
    samples = torch.rand((16, 4), generator=torch.Generator().manual_seed(0))
    samples[:, 0] = 0.085 + 0.04 * samples[:, 0]
    samples[:, 1] = 0.015 + 0.01 * samples[:, 1]
    samples[:, 2:] = (samples[:, 2:] - 0.5) * (samples[:, :1] - samples[:, 1:2])
    return samples


@dataclass
class _HookGeometry:
    base: torch.Tensor
    workspace: torch.Tensor
    hook_offset: torch.Tensor
    handle_offset: torch.Tensor
    initial_distance: torch.Tensor


@dataclass
class _InsertionGeometry:
    fixture: int
    fixture_pos: torch.Tensor
    fixture_quat: torch.Tensor
    peg_size: torch.Tensor
    hole_size: torch.Tensor
    hole_offset: torch.Tensor


def build_scene(task: str, vision: bool = False) -> Scene:
    """The Panda at its table and task `task`'s props, which the MJCF names in the custom text `tabletop/task`."""
    panda = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    base = BASE
    if task == "roll":
        half_heading = -math.pi / 4
        base = (-0.1, 1.0, 0.0, math.cos(half_heading), 0.0, 0.0, math.sin(half_heading))
    scene = table_spec([(panda, base)])
    scene.add_text(name="tabletop/task", data=task)
    world = scene.worldbody
    object_name = _Geometry.OBJECT.get(task, "cube")
    props = (object_name, "support") if task in _Geometry.STACK_TASKS else (object_name,)
    if task == "pyramid":
        props += ("top",)
    uses_tool = task in ("poke", "hook")
    if uses_tool:
        props = (object_name, "tool")
    height = (
        _Geometry.BALL_RADIUS if task == "roll" else _Geometry.PEG_HALF_WIDTH if task == "stand_peg" else CUBE_HALF_SIZE
    )
    for i, name in enumerate(props):
        peg = name in ("peg", "tool")
        half_height = _Geometry.PEG_HALF_WIDTH if peg else height
        body = world.add_body(name=name, pos=(0, 0.12 * i, half_height))
        body.add_freejoint(name=name)
        if name == "tool" and task == "hook":
            for center, size, density in (
                ((0.1, 0, 0), (0.1, 0.025, 0.025), 500),
                ((0.175, 0.05, 0), (0.025, 0.05, 0.025), 1000),
            ):
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=center,
                    size=size,
                    density=density,
                    rgba=(0.13, 0.58, 0.29, 1),
                    friction=(0.5, 0.005, 0.0001),
                )
            continue
        size = (_Geometry.PEG_HALF_LENGTH, half_height, half_height) if peg else (half_height,) * 3
        if name == "ball":
            size = (half_height, 0, 0)
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE if name == "ball" else mujoco.mjtGeom.mjGEOM_BOX,
            size=size,
            density=1000,
            friction=(0.5, 0.005, 0.0001),
            rgba=((0.82, 0.12, 0.09, 1), (0.13, 0.58, 0.29, 1), (0.14, 0.32, 0.70, 1))[i],
        )
    if task not in _Geometry.NO_GOAL_BODY:
        goal = world.add_body(name="goal", pos=(0.2, 0, 0.001), mocap=True)
        if task in ("push", "pull", "roll", "poke"):
            goal.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=(0.05 if task == "poke" else 0.1, 0.001, 0),
                rgba=(0.24, 0.65, 0.34, 1),
                contype=0,
                conaffinity=0,
            )
        elif task == "bin":
            t = _Geometry.BIN_BOTTOM_HALF_HEIGHT
            goal.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=(0.025, 0.025, t), rgba=(0.12, 0.55, 0.45, 1))
            for dims, center in (
                ((t, 0.025, 0.005), (-0.0225, 0, t + 0.005)),
                ((t, 0.025, 0.005), (0.0225, 0, t + 0.005)),
                ((0.02, t, 0.005), (0, -0.0225, t + 0.005)),
                ((0.02, t, 0.005), (0, 0.0225, t + 0.005)),
            ):
                goal.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=dims, rgba=(0.12, 0.55, 0.45, 1))
    for side in ("left", "right"):
        name = f"panda_{side}finger"
        for geom in scene.body(name).geoms:
            geom.friction[0] = 2
        grasp_objects = (
            ("tool",)
            if uses_tool
            else (object_name,)
            if task in ("lift", "stack", "bin", "stand_peg", "insert")
            else ()
        )
        if task == "pyramid":
            grasp_objects = (object_name, "top")
        for i, target in enumerate(grasp_objects):
            sensor = f"{side}_force" if i == 0 else f"{side}_force_{target}"
            mjcf_scene.build_contact_sensor(
                scene,
                sensor,
                (mujoco.mjtObj.mjOBJ_BODY, name),
                (mujoco.mjtObj.mjOBJ_BODY, target),
                data=("force",),
                reduce="netforce",
            )
    add_panda_drives(scene)
    wrist_yaw = -math.pi / 4 if task in (*_Geometry.STACK_TASKS, "insert") else math.pi / 4
    home = (0, math.pi / 8, 0, -5 * math.pi / 8, 0, 3 * math.pi / 4, wrist_yaw, 0.04, 0.04)
    scene.add_key(
        name="home",
        qpos=[*home, *(v for name in props for v in (*scene.body(name).pos, 1, 0, 0, 0))],
        ctrl=home,
    )
    if vision:
        eye = torch.tensor((0.3, 0.0, 0.6))
        R_world_camera = look_at_rotation(eye, torch.tensor((-0.1, 0, 0.1)), torch.tensor((0.0, 0, 1)))
        world.add_camera(
            name="table_camera", pos=eye.tolist(), xyaxes=R_world_camera[:, :2].T.flatten().tolist(), fovy=90
        )
    if task != "insert":
        return Scene(scene, torch_stream=True, key="home", nconmax=64, njmax=256)
    models = []
    for length, width, dy, dz in _insertion_sizes().tolist():
        model = scene.copy()
        peg = model.body("peg")
        peg.geoms[0].size[:] = (length, width, width)
        peg.pos[2] = width
        fixture = model.worldbody.add_body(name="fixture", pos=(0, 0.3, length), mocap=True)
        clearance = width + 0.003
        for axis, offset in ((1, dy), (2, dz)):
            for side in (-1, 1):
                inner_edge = offset + side * clearance
                half_size = [length, length, length]
                half_size[axis] = (length - side * inner_edge) / 2
                center = [0.0, 0.0, 0.0]
                center[axis] = inner_edge + side * half_size[axis]
                fixture.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=half_size, rgba=(0.25, 0.46, 0.62, 1))
        models.append(model)
    return Scene(models, torch_stream=True, nconmax=64, njmax=256)  # the pegs' worlds in turn


def _separate_cubes(center: torch.Tensor, count: int, clearance: float) -> Tuple[torch.Tensor, ...]:
    region = center.new_tensor((0.1, 0.2))
    corners = center[:, None] + region * center.new_tensor(((-1, -1), (-1, 1), (1, -1), (1, 1)))
    starts = [(2 * torch.rand_like(center) - 1) * region + center]
    worlds = torch.arange(center.shape[0], device=center.device)
    for _ in range(count - 1):
        existing = torch.stack(starts, dim=1)
        choices = center[:, None, :] + center.new_empty((len(center), 16, 2)).uniform_(-1, 1) * region
        allowed = ((choices[:, :, None] - existing[:, None]).norm(dim=-1) >= clearance).all(dim=2)
        fallback = (corners[:, :, None] - existing[:, None]).norm(dim=-1).amin(dim=2).argmax(dim=1)
        first = allowed.int().argmax(dim=1)
        starts.append(torch.where(allowed.any(dim=1, keepdim=True), choices[worlds, first], corners[worlds, fallback]))
    return tuple(starts)


def joint_targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Arm joint targets up to 0.1 rad from the joints, and finger targets from -0.01 m (squeezing) to 0.04 m (open)."""
    q = env.sim.entity("panda_").data.joint_pos
    return torch.cat((q[:, :7] + 0.1 * action[:, :7], 0.015 + 0.025 * action[:, 7:]), dim=-1)


def panda_grasped(
    sim: Sim, left_id: int, right_id: int, left_sensor: str, right_sensor: str, threshold: float
) -> torch.Tensor:
    """Both finger contact forces reach 0.5 N and point along the fingers' opening axis within cosine `threshold`."""
    R_world_body = sim.data.torch.xmat
    # The left finger opens along local Y and the right finger opens along negative local Y.
    left_force = -sim.get_sensor(left_sensor)
    right_force = sim.get_sensor(right_sensor)
    left, right = left_force.norm(dim=1), right_force.norm(dim=1)
    left_open = (left_force * R_world_body[:, left_id, :, 1]).sum(dim=1)
    right_open = (right_force * R_world_body[:, right_id, :, 1]).sum(dim=1)
    return (left >= 0.5) & (right >= 0.5) & (left_open >= threshold * left) & (right_open >= threshold * right)


def _xyz_yaw(R_world_body: torch.Tensor) -> torch.Tensor:
    return torch.atan2(-R_world_body[:, 0, 1], R_world_body[:, 0, 0])


class RollProgress(Component):
    """Remember which worlds have reached the ball during the current episode."""

    def __init__(self, env: Env):
        self.reached = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def reset(self, mask: torch.Tensor):
        self.reached.masked_fill_(mask, False)


def reach(distance: torch.Tensor) -> torch.Tensor:
    """1 - tanh(5 x distance): 1 at the target, toward 0 far from it."""
    return 1 - torch.tanh(5 * distance)


class Tabletop(Component):
    """Task `tabletop/task` of the scene's MJCF: its props, goal and geometry; its resets, state and scores."""

    def __init__(self, env: Env):
        mjm, data = env.sim.mjm, env.sim.data.torch
        task = self.task = env.sim.text("tabletop/task")
        """The task: lift, stack, pyramid, push, pull, bin, roll, stand_peg, poke, hook or insert."""
        q = data.qpos
        self.object: Entity = env.sim.entity(_Geometry.OBJECT.get(task, "cube"))
        """The prop the task moves."""
        self.home = q.new_tensor(mjm.key("home").qpos[:9])
        """The arm's and fingers' home."""
        self.above = q.new_tensor(
            (0, 0, CUBE_HALF_SIZE + _Geometry.BIN_BOTTOM_HALF_HEIGHT if task == "bin" else 2 * CUBE_HALF_SIZE)
        )
        """The placed prop's offset from its support (`stack`) or the bin (`bin`)."""
        self.grasp_alignment = math.cos(math.radians(20 if task in ("hook", "insert") else 85))
        """The cosine of the largest angle between a finger's force and its opening axis in a grasp."""
        self.goal: Any = None if task in _Geometry.NO_GOAL_BODY else data.mocap_pos[:, int(mjm.body("goal").mocapid[0])]
        """The goal body's position `(num_envs, 3)`, a view of `mocap_pos`; None: the task has none."""
        self.tip = q.new_tensor((_Geometry.PEG_HALF_LENGTH, 0, 0))
        """The tool's tip from its origin (`poke`)."""
        self.hook: Any = None
        self.insertion: Any = None
        if task == "hook":
            base_pos = q.new_tensor(BASE[:3])
            workspace = base_pos + q.new_tensor((0.05, 0, 0))
            self.hook = _HookGeometry(
                base_pos,
                workspace,
                q.new_tensor((-0.07, -0.067, 0)),
                q.new_tensor((0.02, 0, 0)),
                (q.new_tensor((0.45, 0, 0.01)) - workspace).norm(),
            )
        if task == "insert":
            samples = _insertion_sizes()
            counts = torch.bincount(torch.arange(env.num_envs) % len(samples), minlength=len(samples))
            dimensions = torch.repeat_interleave(samples, counts, dim=0).to(q)  # each world's scene's
            fixture = mjm.body("fixture").id
            mocap = int(mjm.body_mocapid[fixture])
            self.insertion = _InsertionGeometry(
                fixture=fixture,
                fixture_pos=data.mocap_pos[:, mocap],
                fixture_quat=data.mocap_quat[:, mocap],
                peg_size=dimensions[:, (0, 1, 1)],
                hole_size=dimensions[:, 1] + 0.003,
                hole_offset=torch.cat((torch.zeros_like(dimensions[:, :1]), dimensions[:, 2:]), dim=1),
            )

    def place(self, env: Env, mask: torch.Tensor):
        """The arm near home, and the props and the goal at random, in the worlds `mask` marks."""
        data, n, task = env.sim.data.torch, env.num_envs, self.task
        home = self.home.expand(n, -1).clone()
        home[:, :7] += 0.02 * torch.randn_like(home[:, :7])
        data.qpos[:, :9].copy_(torch.where(mask[:, None], home, data.qpos[:, :9]))
        data.ctrl.copy_(torch.where(mask[:, None], home, data.ctrl))
        data.sensordata.masked_fill_(mask[:, None], 0)
        center = home.new_empty((n, 2)).uniform_(-0.1, 0.1)
        cube_xy = center
        props: Sequence[Tuple[Entity, torch.Tensor]] = ((self.object, cube_xy),)
        if task in _Geometry.STACK_TASKS:
            support = env.sim.entity("support")
            cubes = (self.object, support, env.sim.entity("top")) if task == "pyramid" else (self.object, support)
            padding = 0.001 if task == "stack" else 0
            center = torch.zeros_like(center) if task == "pyramid" else center
            props = tuple(
                zip(cubes, _separate_cubes(center, len(cubes), 2 * (math.sqrt(2) * CUBE_HALF_SIZE + padding)))
            )
        if task == "poke":
            cube_xy = center.clone()
            cube_xy[:, 0] += _Geometry.PEG_HALF_LENGTH + 0.1
            cube_xy[:, 1].uniform_(-0.1, 0.1)
            props = ((self.object, cube_xy), (env.sim.entity("tool"), center))
        if task == "hook":
            cube_xy = center.clone()
            cube_xy[:, 0].uniform_(0.05, 0.25)
            cube_xy[:, 1].uniform_(-0.25, 0.05)
            center.uniform_(-0.3, -0.1)
            props = ((self.object, cube_xy), (env.sim.entity("tool"), center))
        if task == "roll":
            cube_xy[:, 0].uniform_(-0.4, 0.2)
            cube_xy[:, 1].uniform_(0.5, 0.7)
        elif task == "bin":
            cube_xy[:, 0].uniform_(-0.1, -0.05)
        elif task == "insert":
            cube_xy[:, 1].uniform_(-0.3, 0)
        for root, xy in props:
            start = root.data.default_root_state[:7].expand(n, -1).clone()
            start[:, :2] = xy
            if task == "stand_peg":
                start[:, 3:5] = math.sqrt(0.5)
            elif task == "insert":
                start[:, 2] = self.insertion.peg_size[:, 1]
                heading = home.new_empty(n).uniform_(math.pi / 6, 5 * math.pi / 6)
                start[:, 3], start[:, 6] = (heading / 2).cos(), (heading / 2).sin()
            elif task in ("lift", *_Geometry.STACK_TASKS) or (task in ("poke", "hook") and root is self.object):
                limit = math.pi / 6 if task in ("poke", "hook") else math.pi
                yaw = home.new_empty(n).uniform_(-limit, limit)
                start[:, 3], start[:, 6] = (yaw / 2).cos(), (yaw / 2).sin()
            if task == "hook" and root is self.object:
                start[:, 2] = 0.025
            root.write_root_link_pose_to_sim(start, mask)
        if task == "insert":
            p = home.new_empty((n, 3))
            p[:, 0].uniform_(-0.05, 0.05)
            p[:, 1].uniform_(0.2, 0.4)
            p[:, 2] = self.insertion.peg_size[:, 0]
            q_wxyz = home.new_zeros((n, 4))
            heading = home.new_empty(n).uniform_(3 * math.pi / 8, 5 * math.pi / 8)
            q_wxyz[:, 0], q_wxyz[:, 3] = (heading / 2).cos(), (heading / 2).sin()
            self.insertion.fixture_pos.copy_(torch.where(mask[:, None], p, self.insertion.fixture_pos))
            self.insertion.fixture_quat.copy_(torch.where(mask[:, None], q_wxyz, self.insertion.fixture_quat))
        if task not in _Geometry.NO_GOAL_BODY:
            goal = self.goal
            goal_pos = home.new_empty((n, 3))
            if task == "lift":
                goal_pos[:, :2].uniform_(-0.1, 0.1)
                goal_pos[:, 2].uniform_(CUBE_HALF_SIZE, CUBE_HALF_SIZE + 0.3)
            elif task == "roll":
                goal_pos[:, 0].uniform_(-0.4, 0.2)
                goal_pos[:, 1].uniform_(-0.9, -0.7)
                goal_pos[:, 2] = 0.001
            elif task == "bin":
                goal_pos[:, 0].uniform_(0, 0.1)
                goal_pos[:, 1].uniform_(-0.1, 0.1)
                goal_pos[:, 2] = _Geometry.BIN_BOTTOM_HALF_HEIGHT
            else:
                goal_pos[:, :2] = cube_xy
                goal_pos[:, 0] += {"push": 0.2, "pull": -0.2, "poke": 0.1}[task]
                goal_pos[:, 2] = 0.001
            goal.copy_(torch.where(mask[:, None], goal_pos, goal))

    def grasped(self, env: Env, target: str = "") -> torch.Tensor:
        """Whether the fingers grasp the object (`target`: the prop of their `{side}_force_{target}` sensors)."""
        mjm, suffix = env.sim.mjm, f"_{target}" if target else ""
        return panda_grasped(
            env.sim,
            mjm.body("panda_leftfinger").id,
            mjm.body("panda_rightfinger").id,
            f"left_force{suffix}",
            f"right_force{suffix}",
            self.grasp_alignment,
        )

    def state(self, env: Env, vision: bool = False) -> torch.Tensor:
        """The arm, the hand and the goal, and without `vision` the props, as a flat observation."""
        data, task, tcp_id = env.sim.data.torch, self.task, env.sim.mjm.body("panda_hand_tcp").id
        cube = self.object
        tcp = data.xpos[:, tcp_id]
        robot = env.sim.entity("panda_").data
        fields = [robot.joint_pos, robot.joint_vel]
        if task in ("lift", "bin"):
            fields.append(self.grasped(env))
        fields.extend((tcp, data.xquat[:, tcp_id]))
        if task in ("lift", "pull", "bin") or (task in ("push", "roll") and not vision):
            fields.append(self.goal)
        if not vision:
            pos = cube.data.root_link_pos_w
            fields.extend((pos, data.xquat[:, cube.root_body]))
            if task == "lift":
                fields.extend((pos - tcp, self.goal - pos))
            elif task == "bin":
                fields.append(pos - tcp)
            elif task == "roll":
                fields.extend((data.qvel[:, 9:12], pos - tcp, self.goal - pos))
            elif task == "poke":
                tool = env.sim.entity("tool")
                origin = tool.data.root_link_pos_w
                fields.extend(
                    (
                        origin,
                        data.xquat[:, tool.root_body],
                        origin,
                        origin - tcp,
                        pos - origin,
                        self.goal - pos,
                        origin + self.tip - pos,
                    )
                )
            elif task == "hook":
                tool = env.sim.entity("tool")
                fields.extend((tool.data.root_link_pos_w, data.xquat[:, tool.root_body]))
            elif task == "insert":
                fixture = self.insertion.fixture
                hole = data.xpos[:, fixture] + (
                    data.xmat[:, fixture] @ self.insertion.hole_offset.unsqueeze(-1)
                ).squeeze(-1)
                fields.extend((self.insertion.peg_size, hole, data.xquat[:, fixture], self.insertion.hole_size))
            elif task == "stack":
                support = env.sim.entity("support")
                support_pos = support.data.root_link_pos_w
                fields.extend(
                    (support_pos, data.xquat[:, support.root_body], pos - tcp, support_pos - tcp, support_pos - pos)
                )
            elif task == "pyramid":
                support, top = env.sim.entity("support"), env.sim.entity("top")
                bottom_pos, top_pos = support.data.root_link_pos_w, top.data.root_link_pos_w
                fields.extend((bottom_pos, data.xquat[:, support.root_body], top_pos, data.xquat[:, top.root_body]))
                fields.extend(
                    (pos - tcp, bottom_pos - tcp, top_pos - tcp, bottom_pos - pos, top_pos - bottom_pos, top_pos - pos)
                )
        return mdp.pack_observation(env.num_envs, *fields)

    def outcomes(self, env: Env) -> Tuple[torch.Tensor, torch.Tensor]:
        """Each world's success and dense reward."""
        data, task, cube = env.sim.data.torch, self.task, self.object.data
        pos, tcp = cube.root_link_pos_w, data.xpos[:, env.sim.mjm.body("panda_hand_tcp").id]
        if task == "lift":
            grasp = self.grasped(env)
            gap = (self.goal - pos).norm(dim=1)
            speed = data.qvel[:, :7]
            placed = gap <= 0.025
            success = placed & (speed.abs().amax(dim=1) <= 0.2)
            reward = reach((pos - tcp).norm(dim=1)) + grasp * (1 + reach(gap)) + placed * reach(speed.norm(dim=1))
            return success, torch.where(success, 5, reward)
        if task in ("stack", "bin"):
            grasp = self.grasped(env)
            base = env.sim.entity("support").data.root_link_pos_w if task == "stack" else self.goal
            offset = base + self.above - pos
            v = data.qvel[:, 9:12].norm(dim=1)
            omega = data.qvel[:, 12:15].norm(dim=1)
            tolerance = math.sqrt(2) * CUBE_HALF_SIZE + 0.005 if task == "stack" else 0.005
            placed = (offset[:, :2].norm(dim=1) <= tolerance) & (offset[:, 2].abs() <= 0.005)
            success = placed & (v <= 0.01) & (omega <= 0.5) & ~grasp
            open_fraction = data.qpos[:, 7:9].sum(dim=1) / 0.08
            stable = 1 - torch.tanh(10 * v + omega)
            if task == "bin":
                still = data.qvel[:, :7].abs().amax(dim=1) <= 0.2
                released = (torch.where(grasp, open_fraction, 16) + stable + still) / 3
            else:
                released = (torch.where(grasp, open_fraction, 1) + stable) / 2
            transport = torch.where(grasp, 4 + reach(offset.norm(dim=1)), 2 * reach((pos - tcp).norm(dim=1)))
            reward = torch.where(placed, 6 + released, transport)
            return success, torch.where(success, 8 if task == "stack" else 13, reward)
        if task == "stand_peg":
            R_world_peg = data.xmat[:, self.object.root_body]
            yaw = _xyz_yaw(R_world_peg)
            gap = (pos[:, 2] - _Geometry.PEG_HALF_LENGTH).abs()
            success = ((yaw.abs() - math.pi / 2).abs() < 0.08) & (gap < 0.005)
            approach = torch.where(self.grasped(env), 1, reach((pos - tcp).norm(dim=1)))
            reward = R_world_peg[:, 2, 0].abs() + reach(gap) + 0.2 * approach
            return success, torch.where(success, 3, reward)
        if task == "roll":
            away = pos - self.goal
            hit_point = pos + (_Geometry.BALL_RADIUS + 0.05) * torch.nn.functional.normalize(away, dim=1)
            hand_gap = (hit_point - tcp).norm(dim=1)
            goal_gap = away[:, :2].norm(dim=1)
            reached = env.component(RollProgress).reached.logical_or_(hand_gap < 0.04)
            success = goal_gap < 0.1
            reward = torch.where(reached, 21 - 20 * goal_gap.tanh(), 1 - (2 * hand_gap).tanh())
            return success, torch.where(success, 30, reward)
        if task == "pyramid":
            bottom_pos = env.sim.entity("support").data.root_link_pos_w
            top_pos = env.sim.entity("top").data.root_link_pos_w
            reach_limit = 2 * math.sqrt(2) * CUBE_HALF_SIZE + 0.005
            first, second = data.qvel[:, 9:15], data.qvel[:, 21:27]
            first_free = (first[:, :3].norm(dim=1) <= 0.01) & (first[:, 3:].norm(dim=1) <= 0.5) & ~self.grasped(env)
            top_free = (
                (second[:, :3].norm(dim=1) <= 0.01) & (second[:, 3:].norm(dim=1) <= 0.5) & ~self.grasped(env, "top")
            )
            top_offset = torch.stack((top_pos - pos, top_pos - bottom_pos), dim=1)
            above = ((top_offset[:, :, :2].norm(dim=2) <= reach_limit) & (top_offset[:, :, 2].abs() > 0.02)).all(dim=1)
            success = first_free & top_free & above & ((pos - bottom_pos)[:, :2].norm(dim=1) <= reach_limit)
            return success, success.float()
        if task == "poke":
            tool = env.sim.entity("tool")
            tool_pos = tool.data.root_link_pos_w
            distance = (tool_pos - tcp).norm(dim=1)
            yaw_tool = _xyz_yaw(data.xmat[:, tool.root_body])
            yaw_cube = _xyz_yaw(data.xmat[:, self.object.root_body])
            yaw_gap = (yaw_tool - yaw_cube).abs()
            tip_distance = (tool_pos[:, :2] + self.tip[:2] - pos[:, :2]).norm(dim=1)
            goal_offset = self.goal - pos
            placed = goal_offset[:, :2].norm(dim=1) < 0.05
            speed = data.qvel[:, :7]
            success = placed & (speed.abs().amax(dim=1) <= 0.2)
            tool_in_hand = self.grasped(env) & (distance < 0.01)
            positioned = tool_in_hand & (tip_distance <= CUBE_HALF_SIZE + 0.005) & (yaw_gap < 0.05)
            reach_tool = torch.where(tool_in_hand, 4 + reach(tip_distance) + reach(yaw_gap), 2 * reach(distance))
            reward = torch.where(positioned, 7 + reach(goal_offset.norm(dim=1)), reach_tool) + placed * reach(
                speed.norm(dim=1)
            )
            return success, torch.where(success, 10, reward)
        if task == "hook":
            tool_pos = env.sim.entity("tool").data.root_link_pos_w
            reach_tool = 2 * reach((tool_pos + self.hook.handle_offset - tcp).norm(dim=1))
            hook_gap = (pos + self.hook.hook_offset - tool_pos).norm(dim=1)
            progress = 1 - (pos - self.hook.workspace).norm(dim=1) / self.hook.initial_distance
            success = (pos[:, :2] - self.hook.base[:2]).norm(dim=1) < 0.6
            reward = reach_tool + self.grasped(env) * (
                2 + 1.5 * (1 - (3 * hook_gap).tanh()) + 3 * progress * (hook_gap < 0.05)
            )
            reward = reward - 2 * (pos[:, 0] > 0.5) + 5 * success
            return success, reward
        if task == "insert":
            fixture = self.insertion.fixture
            R_world_fixture = data.xmat[:, fixture]
            R_fixture_world = R_world_fixture.transpose(1, 2)
            center = (R_fixture_world @ (pos - data.xpos[:, fixture]).unsqueeze(-1)).squeeze(
                -1
            ) - self.insertion.hole_offset
            peg_axis = data.xmat[:, self.object.root_body, :, 0]
            tip = center + (R_fixture_world @ peg_axis.unsqueeze(-1)).squeeze(-1) * self.insertion.peg_size[:, :1]
            success = (tip[:, 0] >= -0.015) & (tip[:, 1:].abs().amax(dim=1) <= self.insertion.hole_size)
            approach = 1 - (4 * (pos - 0.06 * peg_axis - tcp).norm(dim=1)).tanh()
            tip_gap, center_gap = tip[:, 1:].norm(dim=1), center[:, 1:].norm(dim=1)
            aligned = (tip_gap < 0.01) & (center_gap < 0.01)
            align_reward = 3 * (1 - (0.5 * (tip_gap + center_gap) + 4.5 * torch.maximum(tip_gap, center_gap)).tanh())
            reward = approach + self.grasped(env) * (1 + align_reward + aligned * 5 * reach(tip.norm(dim=1)))
            return success, torch.where(success, 10, reward)
        offset = pos - tcp
        offset[:, 0] += -CUBE_HALF_SIZE - 0.005 if task == "push" else CUBE_HALF_SIZE + 0.01
        distance = offset.norm(dim=1)
        gap = (self.goal[:, :2] - pos[:, :2]).norm(dim=1)
        success = gap < 0.1
        move = reach(gap) * (distance < 0.01)
        if task == "push":
            success &= pos[:, 2] < CUBE_HALF_SIZE + 0.005
            move = move * (1 + reach((pos[:, 2] - CUBE_HALF_SIZE).abs()))
        return success, torch.where(success, 4 if task == "push" else 3, reach(distance) + move)

    def success(self, env: Env) -> torch.Tensor:
        """Whether each world completed the task."""
        return self.outcomes(env)[0]

    def reward(self, env: Env) -> torch.Tensor:
        """Each world's dense reward."""
        return self.outcomes(env)[1]


PANDA_LIFT_CUBE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=Build(build_scene, task="lift"),
    devices={"arm": PandaDriver},
    actions=Action(joint_targets, device="arm", clip=1.0),
    components={"table": Tabletop},
    observations={group: [Observation(Tabletop.state, pure=True)] for group in ("policy", "critic")},
    rewards={"task": Reward(Tabletop.reward, weight=1 / DT)},
    terminations={"success": Termination(Tabletop.success), "timeout": Termination.after_steps(50)},
    resets={"sim": Reset(mdp.reset_sim), "table": Reset(Tabletop.place)},
)
PANDA_LIFT_CUBE_RGB = replace(
    PANDA_LIFT_CUBE,
    scene=Build(build_scene, task="lift", vision=True),
    cameras={"camera": RenderConfig("table_camera")},
    observations={
        "policy": [Observation(Tabletop.state, vision=True, pure=True)],
        "critic": [Observation(Tabletop.state, pure=True)],
        "rgb": [Observation(mdp.rgb)],
    },
)
PANDA_STACK_CUBES = replace(PANDA_LIFT_CUBE, scene=Build(build_scene, task="stack"))
PANDA_STACK_PYRAMID = replace(
    PANDA_LIFT_CUBE,
    scene=Build(build_scene, task="pyramid"),
    terminations={"success": Termination(Tabletop.success), "timeout": Termination.after_steps(250)},
)
PANDA_PUSH_CUBE = replace(PANDA_LIFT_CUBE, scene=Build(build_scene, task="push"))
PANDA_PULL_CUBE = replace(PANDA_LIFT_CUBE, scene=Build(build_scene, task="pull"))
PANDA_PLACE_SPHERE = replace(PANDA_LIFT_CUBE, scene=Build(build_scene, task="bin"))
PANDA_STAND_PEG = replace(PANDA_LIFT_CUBE, scene=Build(build_scene, task="stand_peg"))
PANDA_POKE_CUBE = replace(PANDA_LIFT_CUBE, scene=Build(build_scene, task="poke"))
PANDA_HOOK_CUBE = replace(
    PANDA_LIFT_CUBE,
    scene=Build(build_scene, task="hook"),
    terminations={"success": Termination(Tabletop.success), "timeout": Termination.after_steps(100)},
)
PANDA_INSERT_PEG_SIDE = replace(
    PANDA_LIFT_CUBE,
    scene=Build(build_scene, task="insert"),
    terminations={"success": Termination(Tabletop.success), "timeout": Termination.after_steps(100)},
)
PANDA_ROLL_BALL = replace(
    PANDA_LIFT_CUBE,
    scene=Build(build_scene, task="roll"),
    components={"table": Tabletop, "progress": RollProgress},
    terminations={"success": Termination(Tabletop.success), "timeout": Termination.after_steps(80)},
)


__all__ = [
    "PANDA_HOOK_CUBE",
    "PANDA_INSERT_PEG_SIDE",
    "PANDA_LIFT_CUBE",
    "PANDA_LIFT_CUBE_RGB",
    "PANDA_PLACE_SPHERE",
    "PANDA_POKE_CUBE",
    "PANDA_PULL_CUBE",
    "PANDA_PUSH_CUBE",
    "PANDA_ROLL_BALL",
    "PANDA_STACK_CUBES",
    "PANDA_STACK_PYRAMID",
    "PANDA_STAND_PEG",
]
