"""Lift: a YAM arm carries a cube to random targets on MuJoCo Warp worlds; `LIFT` is its config."""

import re
from dataclasses import replace
from typing import Literal, Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch
import warp as wp

from robokit import mdp
from robokit.assets.robots.arms import yam
from robokit.env import (
    Action,
    Build,
    Component,
    Env,
    EnvConfig,
    Event,
    Observation,
    Reset,
    Reward,
    Scene,
    Termination,
    Use,
)
from robokit.sim import RenderConfig, SceneConfig, Sim, SimDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


PHYSICS = SceneConfig(
    cone=mujoco.mjtCone.mjCONE_ELLIPTIC, impratio=10.0, iterations=10, ls_iterations=20, ccd_iterations=50
)


def _setup(sim: Sim) -> None:
    """Let a contact sensor match 64 contacts and randomize the fingertip pads' friction."""
    mjm = sim.mjm
    sim.opt.contact_sensor_maxmatch = 64  # contacts a contact sensor can match
    # fingertip pad friction: uniform for sliding, log-uniform for torsion and rolling
    pads = [g for g in range(mjm.ngeom) if re.fullmatch(r"robot/[lr]f_down(6|7|8|9|10|11)_collision", mjm.geom(g).name)]
    for axis, (low, high) in enumerate(((0.3, 1.5), (1e-4, 2e-2), (1e-5, 5e-3))):
        sim.set_random("geom_friction", (pads, axis), [low] * len(pads), [high] * len(pads), log=axis > 0)


def build_scene(
    physics: SceneConfig = PHYSICS, *, vision: Optional[Literal["rgb", "depth", "segmentation"]] = None
) -> Scene:
    """The YAM arm (entity `robot`, 90% soft limits) 1 cm above the floor and a 4 cm cube (three with segmentation)."""
    segmented = vision == "segmentation"
    robot_spec = mjcf_scene.build_robot_spec(yam.MJCF_PATH, prefix="robot/")
    scene_spec = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.01, 1.0, 0.0, 0.0, 0.0))])
    cube_names = ("cube_0", "cube_1", "cube_2") if segmented else ("cube",)
    for index, name in enumerate(cube_names):
        cube = scene_spec.worldbody.add_body(name=name)
        cube.add_freejoint(name=name)
        color = [0.2] * 3 + [1]
        color[index] = 0.8
        cube.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3, mass=0.05, rgba=color)
    # The arm at home, with free cubes at separate positions until their first reset.
    home = [0.0, 1.047, 1.05, -0.9, 0.0, 0.0, 0.01875, -0.01875]
    cube_q = [q for index in range(len(cube_names)) for q in (0.1 * index, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)]
    scene_spec.add_key(name="init_state", qpos=[*home, *cube_q])
    # contact sensor `floor_contact`: the force between link 6's subtree, the gripper, and the floor
    link_6, floor = (mujoco.mjtObj.mjOBJ_XBODY, "robot/link_6"), (mujoco.mjtObj.mjOBJ_GEOM, "floor")
    mjcf_scene.build_contact_sensor(scene_spec, "floor_contact_link_6_force", link_6, floor, data=("force",))
    return Scene(
        physics.apply(scene_spec),
        setup=_setup,
        torch_stream=True,
        key="init_state",
        njmax=600,
        nconmax=55 + 120 * len(cube_names) if segmented else 55,
        step_refresh=vision is not None,
    )


class Target(Component):
    """The cube's target, new at each reset and (`retarget`) every `period` s, each time with the cube respawned.

    Args:
        target: The target's x, y, z ranges (m).
        cube: The cube's x, y, z (m) and yaw (rad) ranges.
        period: The range of the time to the next target (s).
        site: The gripper's grasp site.
    """

    def __init__(
        self,
        env: Env,
        target: Tuple[Tuple[float, float], ...] = ((0.3, 0.5), (-0.2, 0.2), (0.2, 0.4)),
        cube: Tuple[Tuple[float, float], ...] = ((0.2, 0.4), (-0.2, 0.2), (0.02, 0.05), (-3.14, 3.14)),
        period: Tuple[float, float] = (8.0, 12.0),
        site: str = "robot/grasp_site",
    ):
        mjm = env.sim.mjm
        names = [mjm.body(i).name for i in range(mjm.nbody) if mjm.body(i).name.startswith("cube")]
        self.cubes = tuple(env.sim.entity(name) for name in names)
        """Every cube (the scene's bodies named `cube*`); each world carries `selected`'s."""
        self.geoms = torch.tensor([int(mjm.body(name).geomadr[0]) for name in names], device=env.device)
        """Each cube's geom id, for the segmentation."""
        self.site = mjm.site(site).id
        self.target_low, self.target_high = torch.tensor(target, device=env.device).T
        self.cube_low, self.cube_high = torch.tensor(cube, device=env.device).T
        self.period = period
        self.target = torch.zeros(env.num_envs, 3, device=env.device)
        self.time_left = torch.zeros(env.num_envs, device=env.device)
        self.selected = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.worlds = torch.arange(env.num_envs, device=env.device)

    @torch.compile
    def sample(self, env: Env, mask: torch.Tensor):
        """A new target and the cube respawned in the worlds `mask` marks: `Reset(Target.sample)`."""
        n, device = env.num_envs, env.device
        target = self.target_low + (self.target_high - self.target_low) * torch.rand(n, 3, device=device)
        self.target.copy_(torch.where(mask[:, None], target, self.target))  # in place: CUDA graphs may replay it
        if len(self.cubes) > 1:
            selected = torch.randint(len(self.cubes), (n,), device=device)
            self.selected.copy_(torch.where(mask, selected, self.selected))
        velocity = torch.zeros(n, 6, device=device)
        zero = torch.zeros(n, device=device)
        for cube in self.cubes:
            spawn = self.cube_low + (self.cube_high - self.cube_low) * torch.rand(n, 4, device=device)
            yaw = spawn[:, 3] / 2
            q_wxyz_world_cube = torch.stack([yaw.cos(), zero, zero, yaw.sin()], 1)
            cube.write_root_link_pose_to_sim(torch.cat([spawn[:, :3], q_wxyz_world_cube], 1), mask)
            cube.write_root_link_velocity_to_sim(velocity, mask)
        lo, hi = self.period
        self.time_left.copy_(torch.where(mask, lo + (hi - lo) * torch.rand(n, device=device), self.time_left))

    def cube_position(self) -> torch.Tensor:
        """Each world's selected cube position in metres."""
        if len(self.cubes) == 1:
            return self.cubes[0].data.root_link_pos_w
        positions = torch.stack([cube.data.root_link_pos_w for cube in self.cubes])
        return positions[self.selected, self.worlds]

    def retarget(self, env: Env):
        """An event: a new target and the cube respawned where the target's time ran out."""
        self.time_left.sub_(env.dt)
        self.sample(env, self.time_left <= 0)
        if env.cameras:
            env.sim.kinematics()

    def offsets(self, env: Env) -> torch.Tensor:
        """The cube from the gripper and the target from the cube (m)."""
        cube = self.cube_position()
        gripper = env.sim.data.torch.site_xpos[:, self.site]
        return torch.cat([cube - gripper, self.target - cube], 1)

    @torch.compile
    def lift(self, env: Env, std: float = 0.3, reach: bool = True) -> torch.Tensor:
        """The cube near its target, a `std` m Gaussian; `reach`: 1 + that, x the gripper near the cube (0.2 m)."""
        cube = self.cube_position()
        near = torch.exp(-((self.target - cube) ** 2).sum(1) / std**2)
        if not reach:
            return near
        gripper = env.sim.data.torch.site_xpos[:, self.site]
        return torch.exp(-((gripper - cube) ** 2).sum(1) / 0.2**2) * (1 + near)

    def target_in_gripper(self, env: Env) -> torch.Tensor:
        """The target expressed in the grasp site's frame (m)."""
        data = env.sim.data.torch
        target_w = self.target - data.site_xpos[:, self.site]
        return (quaternion_to_matrix(data.site_xquat[:, self.site]).mT @ target_w[:, :, None]).squeeze(-1)

    def camera_pixels(self, env: Env, mode: Literal["rgb", "depth", "segmentation"] = "rgb") -> torch.Tensor:
        """The wrist-camera observation in CHW order, with color or clipped depth scaled to [0, 1]."""
        camera = env.cameras["camera"]
        color = camera.render()
        if mode == "rgb":
            return color.movedim(-1, 1).float() / 255
        depth = camera.depth[:, None].clamp(0.01, 0.5) * 2
        if mode == "depth":
            return depth
        instance, obj_type = camera.segmentation.unbind(-1)
        target = self.geoms[self.selected]
        selected = (instance == target[:, None, None]) & (obj_type == int(mujoco.mjtObj.mjOBJ_GEOM))
        return torch.cat([depth, selected[:, None]], 1)


def curriculum(env: Env, step: int):
    """The joint velocity penalty: -0.01, -0.1 after 500 and -1 after 1000 iterations of 24 env steps."""
    env.weights["joint_vel_hinge"] = -1.0 if step >= 1000 * 24 else -0.1 if step >= 500 * 24 else -0.01


LIFT = EnvConfig(
    num_envs=4096,
    dt=0.02,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(mdp.JointTarget.targets, device="arm"),  # 90% of each joint's range is penalty-free
    observations={  # joints from home, their velocities, the cube's offsets, the action; the policy's noisy
        "policy": [
            Observation(mdp.joint_pos, noise=0.01),
            Observation(mdp.joint_vel, noise=1.5),
            Observation(Target.offsets, noise=0.01),
            Observation(mdp.last_action),
        ],
        "critic": [
            Observation(mdp.joint_pos),
            Observation(mdp.joint_vel),
            Observation(Target.offsets),
            Observation(mdp.last_action),
        ],
    },
    components={"action": Use(mdp.JointTarget, scale=0.25, soft=0.9), "target": Target},
    rewards={
        "lift": Reward(Target.lift, weight=1.0),
        "lift_precise": Reward(Target.lift, weight=1.0, std=0.05, reach=False),
        "action_rate_l2": Reward(mdp.action_rate_l2, weight=-0.01),
        "joint_pos_limits": Reward(mdp.joint_pos_limits, weight=-10.0, soft=0.9),
        "joint_vel_hinge": Reward(mdp.joint_vel_limits, weight=-0.01, limit=0.5),  # `curriculum` raises it
    },
    terminations={
        "hit_floor": Termination(mdp.contact_force, sensor="floor_contact", force=10.0),  # the gripper pressed it
        "timeout": Termination(mdp.time_out, time_out=True, steps=1000),  # 20 s
    },
    resets={"arm": Reset(mdp.reset_joints, clamp=True, soft=0.9), "target": Reset(Target.sample)},  # home, in limits
    events={"retarget": Event(Target.retarget)},
    curriculum=curriculum,
)


def reset_lift_camera(env: Env, mask: torch.Tensor, recolor: bool = False):
    """Refresh the wrist camera after resetting poses; `recolor`: new cube colors, on the MuJoCo renderer."""
    if recolor and env.config.renderer == "mujoco":
        colors = wp.to_torch(env.sim.model.geom_rgba)[:, env.sim.mjm.geom("cube").id, :3]
        colors.copy_(torch.where(mask[:, None], torch.rand_like(colors), colors))
    env.sim.forward()


LIFT_RGB = replace(
    LIFT,
    scene=Build(build_scene, vision="rgb"),
    cameras={
        "camera": RenderConfig(
            "robot/camera_d405", (32, 32), options={"mujoco": {"enabled_geom_groups": (0, 3), "use_shadows": False}}
        )
    },
    observations={
        "policy": [  # joints from home, their velocities, the action, the target in the gripper, then the camera
            Observation(mdp.joint_pos, noise=0.01),
            Observation(mdp.joint_vel, noise=1.5),
            Observation(mdp.last_action),
            Observation(Target.target_in_gripper),
            Observation(Target.camera_pixels, mode="rgb"),
        ],
        "critic": LIFT.observations["critic"],
    },
    resets={**LIFT.resets, "camera": Reset(reset_lift_camera, recolor=True)},
    reset_kinematics=False,
)

LIFT_DEPTH = replace(
    LIFT_RGB,
    scene=Build(build_scene, vision="depth"),
    cameras={
        "camera": RenderConfig(
            "robot/camera_d405",
            (32, 32),
            depth=True,
            options={"mujoco": {"enabled_geom_groups": (0, 3), "use_shadows": False}},
        )
    },
    observations={
        **LIFT_RGB.observations,
        "policy": [*LIFT_RGB.observations["policy"][:-1], Observation(Target.camera_pixels, mode="depth")],
    },
    resets={**LIFT.resets, "camera": Reset(reset_lift_camera)},
)

LIFT_CUBES = replace(  # three cubes, the target's segmented in the depth image
    LIFT_RGB,
    scene=Build(build_scene, vision="segmentation"),
    cameras={
        "camera": RenderConfig(
            "robot/camera_d405",
            (32, 32),
            depth=True,
            segmentation=True,
            options={"mujoco": {"enabled_geom_groups": (0, 3), "use_shadows": False}},
        )
    },
    observations={
        "policy": [*LIFT_RGB.observations["policy"][:-1], Observation(Target.camera_pixels, mode="segmentation")],
        "critic": [Observation(term.fn) for term in LIFT_RGB.observations["policy"][:-1]],  # without noise
    },
    resets={**LIFT.resets, "camera": Reset(reset_lift_camera)},
    components={
        **LIFT.components,
        "target": Use(Target, cube=((0.25, 0.4), (-0.15, 0.15), (0.02, 0.05), (-3.14159265, 3.14159265))),
    },
)


__all__ = ["LIFT", "LIFT_CUBES", "LIFT_DEPTH", "LIFT_RGB", "PHYSICS", "Target", "build_scene"]
