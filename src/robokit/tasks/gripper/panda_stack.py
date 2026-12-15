"""Stack three cubes with a Franka Panda using joint targets or Cartesian poses."""

import math
from dataclasses import dataclass, replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Scene, Termination, Use
from robokit.sim import Sim, SimDriver, mjcf_scene
from robokit.tasks.gripper.panda_tabletop import CUBE_HALF_SIZE, add_panda_drives, table_spec
from robokit.tasks.gripper.reach import PoseDriver, PoseTarget


@dataclass(frozen=True)
class Stack:
    """Starting positions for the Panda and the three tabletop cubes."""

    home: Tuple[float, ...] = (0.0444, -0.1894, -0.1107, -2.5148, 0.0044, 2.3775, 0.6952, 0.04, 0.04)
    home_absolute: Tuple[float, ...] = (0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.04, 0.04)
    cubes: Tuple[str, ...] = ("cube_1", "cube_2", "cube_3")
    """The blue, red, and green cubes in observation order."""
    spares: Tuple[str, ...] = ("spare_1", "spare_2", "spare_3")
    """The randomized scene's parked stand-ins, one per cube."""
    xyz: Tuple[Tuple[float, float, float], ...] = ((0.40, 0, 0.0203), (0.55, 0.05, 0.0203), (0.60, -0.1, 0.0203))


STACK = Stack()


def build_scene(pose: str = "", cameras: bool = False, randomize_cubes: bool = False) -> Scene:
    """Use the native Panda tabletop with a base-mounted arm and three vertically stackable cubes."""
    robot = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    for side in ("left", "right"):
        for geom in robot.body(f"panda_{side}finger").geoms:
            geom.friction[0] = 2.0
    spec = table_spec([(robot, (0, 0, 0, 1, 0, 0, 0))])
    if randomize_cubes and pose:
        for body in spec.bodies:
            if body.name.startswith("panda_"):
                body.gravcomp = 1.0
    spec.geom("table").pos[0] = 0.5
    spec.option.iterations, spec.option.ls_iterations = 12, 12
    add_panda_drives(spec, fingers=False)
    for i, (kp, kv) in enumerate(zip((1000, 1000, 750, 750, 300, 300, 300), (20, 20, 4, 4, 2, 2, 2)), start=1):
        name = f"panda_joint{i}"
        drive = spec.actuator(f"{name}_drive")
        drive.set_to_position(kp=400 if pose else kp, kv=80 if pose else kv)
        force = 87.0 if i < 5 else 12.0
        drive.forcerange = (-force, force)
        spec.joint(name).armature = 0.1
    for name in ("panda_finger_joint1", "panda_finger_joint2"):
        spec.joint(name).armature = 0.1
    drive = spec.add_actuator(
        name="finger_drive",
        target="panda_finger_joint1",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
        forcerange=(-200, 200),
        ctrlrange=(0, 0.04),
    )
    drive.set_to_position(kp=350, kv=10)

    blue, red, green = (0.17, 0.33, 0.8, 1), (0.84, 0.11, 0.12, 1), (0.14, 0.62, 0.26, 1)
    yellow = (0.94, 0.75, 0.13, 1)
    spares = STACK.spares if randomize_cubes else ()
    positions = (*STACK.xyz, *((10.0, 10.0, 10.0 + 0.1 * i) for i in range(len(spares))))
    colors = (blue, red, yellow, red, yellow, green) if randomize_cubes else (blue, red, green)
    for name, xyz, rgb in zip((*STACK.cubes, *spares), positions, colors):
        cube = spec.worldbody.add_body(name=name, pos=xyz)
        cube.add_freejoint(name=name)
        cube.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(CUBE_HALF_SIZE,) * 3,
            density=1000,
            friction=(0.85, 0.015, 0.001),
            condim=4,
            rgba=rgb,
        )
    hand = spec.body("panda_hand")
    hand.add_body(name="stack_tip", pos=(0, 0, 0.1034))
    if cameras:
        fovy = math.degrees(2 * math.atan(20.955 / 48))
        spec.worldbody.add_camera(
            name="table", pos=(1.0, 0.0, 0.4), quat=(0.61237, 0.35355, 0.35355, 0.61237), fovy=fovy
        )
        hand.add_camera(name="wrist", pos=(0.13, 0.0, -0.15), quat=(0.03701, 0.70614, 0.70614, 0.03701), fovy=fovy)
    home = STACK.home_absolute if pose == "absolute" else STACK.home
    spec.add_key(
        name="home",
        qpos=[*home, *(v for xyz in positions for v in (*xyz, 1, 0, 0, 0))],
        ctrl=home[:8],
    )
    return Scene(spec, torch_stream=True, key="home", nconmax=64, njmax=416, step_refresh=True)


class ResetStack(Component):
    """Restore the robot and scatter the three cubes across the table with 10 cm clearance."""

    def __init__(self, env: Env):
        mjm = env.sim.mjm
        self.cubes = tuple(env.sim.entity(name) for name in STACK.cubes)
        """The blue, red, and green cubes in observation order."""
        self.cube_ids = tuple(mjm.body(name).id for name in STACK.cubes)
        spares = [name for name in STACK.spares if name in {mjm.body(i).name for i in range(mjm.nbody)}]
        self.spare_cubes = tuple(env.sim.entity(name) for name in spares)
        """The spare cubes, in a randomized scene."""
        robot = env.sim.entity("panda_").data
        self.home = robot.default_joint_pos
        self.low, self.high = robot.soft_joint_pos_limits.T
        self.zero = self.home.new_zeros((env.num_envs, 6))
        self.xy_low = self.home.new_tensor((0.4, -0.1))
        self.xy_span = self.home.new_tensor((0.2, 0.2))
        self.fallback = self.home.new_tensor(STACK.xyz)[None, :, :2]
        self.height = self.home.new_full((env.num_envs, 1), 0.0203)
        self.rows = torch.arange(env.num_envs, device=env.device)
        self.selected_spares = torch.zeros((env.num_envs, 3), dtype=torch.bool, device=env.device)
        self.parked = tuple(
            self.home.new_tensor([*mjm.body(cube.root_body).pos, 1, 0, 0, 0]) for cube in self.spare_cubes
        )

    def sample(self, env: Env, mask: torch.Tensor):
        """Scatter the cubes and return the arm to its starting pose in the selected worlds."""
        arm = self.home[:7] + 0.02 * torch.randn((env.num_envs, 7), device=env.device)
        q = torch.cat((arm, self.home[7:].expand(env.num_envs, -1)), dim=1).clamp(self.low, self.high)
        target = env.sim.data.torch.ctrl
        env.sim.entity("panda_").write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        target.copy_(torch.where(mask[:, None], q[:, :8], target))

        spares = self.spare_cubes
        xy = self.xy_low + self.xy_span * torch.rand((env.num_envs, 128 if spares else 32, 3, 2), device=env.device)
        if spares:
            p = xy[:, 0, :1]
            valid = torch.ones_like(self.rows, dtype=torch.bool)
            for i in (1, 2):
                offsets = xy[:, :, i, None] - p[:, None]
                allowed = (offsets.square().sum(dim=-1) > 0.1**2).all(dim=2)
                valid &= allowed.any(dim=1)
                candidate = xy[self.rows, allowed.int().argmax(dim=1), i]
                p = torch.cat((p, candidate[:, None]), dim=1)
            p = torch.where(valid[:, None, None], p, self.fallback)
            selected = torch.rand_like(self.selected_spares, dtype=p.dtype) < 0.5
            self.selected_spares.copy_(torch.where(mask[:, None], selected, self.selected_spares))
        else:
            offsets = torch.stack(
                (xy[:, :, 0] - xy[:, :, 1], xy[:, :, 1] - xy[:, :, 2], xy[:, :, 0] - xy[:, :, 2]), dim=2
            )
            allowed = (offsets.square().sum(dim=-1) >= 0.1**2).all(dim=2)
            p = torch.where(
                allowed.any(dim=1)[:, None, None], xy[self.rows, allowed.int().argmax(dim=1)], self.fallback
            )
        for i, cube in enumerate(self.cubes):
            angle = torch.rand_like(self.height) - 0.5
            q_wxyz = torch.cat((angle.cos(), self.zero[:, :2], angle.sin()), dim=1)
            T_world_cube = torch.cat((p[:, i], self.height, q_wxyz), dim=1)
            if spares:
                use_spare = self.selected_spares[:, i : i + 1]
                spares[i].write_root_link_pose_to_sim(torch.where(use_spare, T_world_cube, self.parked[i]), mask)
                spares[i].write_root_link_velocity_to_sim(self.zero, mask)
                T_world_cube = torch.where(use_spare, self.parked[i], T_world_cube)
            cube.write_root_link_pose_to_sim(T_world_cube, mask)
            cube.write_root_link_velocity_to_sim(self.zero, mask)


class StackAction(PoseTarget):
    """Resolve a joint offset, absolute hand pose, or relative TCP twist to Panda drives."""

    def __init__(self, env: Env, mode: str = "joint", joint_reference: Tuple[float, ...] = ()):
        super().__init__(env, absolute=mode == "absolute", arm_dofs=7, entity="panda_", tip="panda_hand")
        self.mode = mode
        self.regularizer = 0.01**2 * torch.eye(6, device=env.device)
        robot = env.sim.entity("panda_").data
        self.home = robot.default_joint_pos[:7]
        if joint_reference:
            self.home = self.home.new_tensor(joint_reference)
        low, high = robot.soft_joint_pos_limits[:7].T
        self.low, self.high = low, high

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        data = env.sim.data.torch
        if self.mode == "joint":
            q = self.home + 0.5 * action[:, :7]
        elif self.absolute:
            point = data.xpos[:, self.tip]
            error = self.orientation_error(data.xquat[:, self.tip], action[:, 3:7])
            q = self.solve(env, point, action[:, :3] - point, error)
        else:
            point = data.xpos[:, self.tip] + 0.107 * data.xmat[:, self.tip, :, 2]
            q = self.solve(env, point, 0.5 * action[:, :3], 0.5 * action[:, 3:6])
        jaw = torch.where(action[:, -1:] >= 0, 0.04, 0.0)
        return torch.cat((q.clamp(self.low, self.high), jaw), dim=1)


def state(env: Env) -> torch.Tensor:
    """Read joint state, object poses and offsets, the end-effector pose, and finger positions."""
    stack, data = env.component(ResetStack), env.sim.data.torch
    robot = env.sim.entity("panda_").data
    positions = [data.xpos[:, index] for index in stack.cube_ids]
    q_wxyz = [data.xquat[:, index] for index in stack.cube_ids]
    if stack.spare_cubes:
        for i, cube in enumerate(stack.spare_cubes):
            use_spare = stack.selected_spares[:, i : i + 1]
            positions[i] = torch.where(use_spare, data.xpos[:, cube.root_body], positions[i])
            q_wxyz[i] = torch.where(use_spare, data.xquat[:, cube.root_body], q_wxyz[i])
    tcp = env.sim.mjm.body("stack_tip").id
    point = data.xpos[:, tcp]
    relative = [p - point for p in positions]
    distances = (positions[0] - positions[1], positions[1] - positions[2], positions[0] - positions[2])
    T_world_cube = [torch.cat((p, q), dim=1) for p, q in zip(positions, q_wxyz)]
    q = robot.joint_pos
    fingers = torch.stack((q[:, -2], -q[:, -1]), dim=1)
    return torch.cat(
        (
            env.action,
            q - robot.default_joint_pos,
            robot.joint_vel,
            *T_world_cube,
            *relative,
            *distances,
            *positions,
            *q_wxyz,
            point,
            data.xquat[:, tcp],
            fingers,
        ),
        dim=1,
    )


def subtasks(env: Env) -> torch.Tensor:
    """Mark proximity with closed fingers and release of the middle cube above the base cube."""
    data = env.sim.data.torch
    p = data.xpos[:, env.component(ResetStack).cube_ids]
    gripper = data.xpos[:, env.sim.mjm.body("stack_tip").id]
    finger_error = (env.sim.entity("panda_").data.joint_pos[:, -2:] - 0.04).abs()
    closed = (finger_error > 0.005).all(dim=1)
    near = (p[:, 1:] - gripper[:, None]).norm(dim=2) < 0.06
    gap = p[:, 1] - p[:, 0]
    stacked = (gap[:, :2].norm(dim=1) < 0.05) & (gap[:, 2].abs() < 0.0518)
    released = (finger_error <= 0.000104).all(dim=1)
    return torch.stack((near[:, 0] & closed, stacked & released, near[:, 1] & closed), dim=1).float()


def success(env: Env, order: Tuple[int, ...] = (0, 1, 2)) -> torch.Tensor:
    """Check that the selected cubes are stacked in order, released, and settled."""
    stack, data = env.component(ResetStack), env.sim.data.torch
    p = data.xpos[:, tuple(stack.cube_ids[i] for i in order)]
    gaps = p[:, 1:] - p[:, :-1]
    above = ((gaps[:, :, :2].norm(dim=2) < 0.04) & (gaps[:, :, 2] > 0) & (gaps[:, :, 2] < 0.0518)).all(dim=1)
    speeds = [stack.cubes[i].data.root_link_vel_w[:, :3].norm(dim=1) for i in order]
    settled = (torch.stack(speeds, dim=1) < 0.05).all(dim=1)
    released = ((env.sim.entity("panda_").data.joint_pos[:, -2:] - 0.04).abs() <= 0.000104).all(dim=1)
    return above & settled & released


def _absolute_arm(sim: Sim) -> PoseDriver:
    return PoseDriver(sim, absolute=True, gripper=True)


def _relative_arm(sim: Sim) -> PoseDriver:
    return PoseDriver(sim, gripper=True)


PANDA_STACK = EnvConfig(
    num_envs=128,
    dt=0.05,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(StackAction.targets, device="arm"),
    observations={
        "policy": [Observation(state)],
        "critic": [Observation(state)],
        "subtask_terms": [Observation(subtasks)],
    },
    terminations={
        "dropped": Termination(mdp.out_of_bounds, keys=STACK.cubes, size=float("inf"), floor=-0.05),
        "success": Termination(success),
        "timeout": Termination.after_steps(600),
    },
    resets={"keyframe": Reset(mdp.reset_sim), "scene": Reset(ResetStack.sample)},
    components={"action": StackAction, "scene": ResetStack},
)

PANDA_STACK_IK_ABS = replace(
    PANDA_STACK,
    scene=Build(build_scene, pose="absolute"),
    devices={"arm": _absolute_arm},
    components={**PANDA_STACK.components, "action": Use(StackAction, mode="absolute")},
)

PANDA_STACK_IK_REL = replace(
    PANDA_STACK,
    scene=Build(build_scene, pose="relative"),
    devices={"arm": _relative_arm},
    components={**PANDA_STACK.components, "action": Use(StackAction, mode="relative")},
)


__all__ = ["PANDA_STACK", "PANDA_STACK_IK_ABS", "PANDA_STACK_IK_REL"]
