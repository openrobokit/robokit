"""Pick objects from the RoboKit YCB catalog and move them to sampled goals."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch
import trimesh
import warp as wp

from robokit import mdp
from robokit.assets.datasets import ycb
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import RenderConfig, mjcf_scene
from robokit.tasks.gripper.panda_tabletop import (
    DT,
    PandaDriver,
    add_panda_drives,
    joint_targets,
    panda_grasped,
    table_spec,
)
from robokit.xform.utils import look_at_rotation


@dataclass(frozen=True)
class Pick:
    """Tabletop arm start, placement radius and the excluded hard-to-grasp objects."""

    q_home: Tuple[float, ...] = (0, 0, 0, -2 * math.pi / 3, 0, 2 * math.pi / 3, math.pi / 4, 0.04, 0.04)
    radius: float = 0.025
    excluded: Tuple[str, ...] = ("022_windex_bottle", "028_skillet_lid", "029_plate", "059_chain")
    grasp_alignment: float = math.cos(math.radians(85))


PICK = Pick()


def build_scene(objects: Tuple[str, ...] = (), pixels: bool = False) -> Scene:
    """The Panda and a scene per official YCB shape, the shapes' resting heights in the custom numeric `ycb/heights`."""
    names = objects or tuple(name for name in ycb.MODELS if name not in PICK.excluded)
    robot = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH)
    source = table_spec([(robot, (-0.615, 0, 0, 1, 0, 0, 0))])
    add_panda_drives(source)
    source.compiler.degree = False
    obj = source.worldbody.add_body(name="object", pos=(0, 0, 0.04))
    obj.add_freejoint(name="object")
    for side in ("left", "right"):
        finger = f"panda_{side}finger"
        for geom in source.body(finger).geoms:
            geom.friction[0] = 2
        obj_type = mujoco.mjtObj.mjOBJ_BODY
        mjcf_scene.build_contact_sensor(
            source, side + "_force", (obj_type, finger), (obj_type, "object"), data=("force",), reduce="netforce"
        )
    if pixels:
        eye = torch.tensor((0.3, 0.0, 0.6))
        R_world_camera = look_at_rotation(eye, torch.tensor((-0.1, 0, 0.1)), torch.tensor((0.0, 0, 1)))
        source.worldbody.add_camera(
            name="table_camera", pos=eye.tolist(), xyaxes=R_world_camera[:, :2].T.flatten().tolist(), fovy=90
        )
        source.body("panda_hand").add_camera(
            name="wrist_camera", pos=(0.05, -0.02, 0.038), xyaxes=(0, -1, 0, -1, 0, 0), fovy=90
        )
    with ThreadPoolExecutor(max_workers=8) as pool:
        files = tuple(pool.map(ycb.model_path, names))
    specs, heights = [], []
    for name, file in zip(names, files):
        scale, density = ycb.MASS_SETTINGS.get(name, (1.0, 1000))
        points = trimesh.load_mesh(file, process=False)
        hull = points.convex_hull
        model = source.copy()
        mesh = model.add_mesh(
            name="shape",
            uservert=(hull.vertices * scale).ravel().tolist(),
            userface=hull.faces.ravel().tolist(),
        )
        height = float(-hull.bounds[0, 2] * scale)
        heights.append(height)
        shape = model.body("object")
        shape.pos[2] = height
        shape.add_geom(
            name="object_collision",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mesh.name,
            density=density,
            friction=(0.8, 0.006, 0.0001),
            rgba=(0.83, 0.30, 0.16, 1),
        )
        model.add_key(name="home", qpos=[*PICK.q_home, 0, 0, height, 1, 0, 0, 0], ctrl=PICK.q_home)
        specs.append(model)
    for model in specs:
        model.add_numeric(name="ycb/heights", data=heights)
    if len(names) == 1:
        return Scene(specs[0], torch_stream=True, key="home", nconmax=48, njmax=196)
    return Scene(specs, torch_stream=True, nconmax=48, njmax=196)  # worlds in turn, each taking its shape's at reset


class PickTarget(Component):
    """Store each world's active shape and target, with per-episode shape sampling for one world."""

    def __init__(self, env: Env):
        self.target = env.sim.data.torch.qpos.new_zeros((env.num_envs, 3))
        self.heights = self.target.new_tensor(env.sim.mjm.numeric("ycb/heights").data)
        """Each shape's resting height on the table."""
        self.count = len(self.heights)
        self.indices = torch.randint(self.count, (env.num_envs,), dtype=torch.int32, device=env.device)
        self.q_home = self.target.new_tensor(PICK.q_home)

    def select(self, env: Env, mask: torch.Tensor):
        """Select the model rows before reset so physics and rendering see the same object."""
        if self.count < 2:
            return
        if env.num_envs == 1:
            roll = torch.randint(self.count, self.indices.shape, dtype=self.indices.dtype, device=env.device)
            self.indices.copy_(torch.where(mask, roll, self.indices))
        env.sim.set_scene(wp.from_torch(mask), wp.from_torch(self.indices))

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset the Panda and sample an upright object and goal with model-specific table height."""
        data, n = env.sim.data.torch, env.num_envs
        q = self.q_home.expand(n, -1).clone()
        q[:, :7] += 0.02 * torch.randn_like(q[:, :7])
        env.sim.entity("panda_").write_joint_state_to_sim(q, torch.zeros_like(q), mask)
        data.ctrl.copy_(torch.where(mask[:, None], q, data.ctrl))
        data.sensordata.masked_fill_(mask[:, None], 0)
        height = self.heights[self.indices.long()]
        transform = q.new_zeros((n, 7))
        transform[:, :2].uniform_(-0.1, 0.1)
        transform[:, 2] = height
        half = q.new_empty(n).uniform_(-math.pi / 2, math.pi / 2)
        transform[:, 3], transform[:, 6] = half.cos(), half.sin()
        env.sim.entity("object").write_root_link_pose_to_sim(transform, mask)
        goal = q.new_empty((n, 3))
        goal[:, :2].uniform_(-0.1, 0.1)
        goal[:, 2].uniform_(0, 0.3).add_(height)
        self.target.copy_(torch.where(mask[:, None], goal, self.target))

    def state(self, env: Env) -> torch.Tensor:
        """Read joint state, hand and object transforms, goal, and relative positions."""
        d, mjm, robot, item = env.sim.data.torch, env.sim.mjm, env.sim.entity("panda_"), env.sim.entity("object")
        tcp, left, right = (mjm.body(name).id for name in ("panda_hand_tcp", "panda_leftfinger", "panda_rightfinger"))
        tip, q_wxyz_world_tip = d.xpos[:, tcp], d.xquat[:, tcp]
        obj, q_wxyz_world_object = item.data.root_link_pos_w, d.xquat[:, item.root_body]
        grasp = panda_grasped(env.sim, left, right, "left_force", "right_force", PICK.grasp_alignment)
        return mdp.pack_observation(
            env.num_envs,
            robot.data.joint_pos,
            robot.data.joint_vel,
            tip,
            q_wxyz_world_tip,
            self.target,
            grasp,
            self.target - tip,
            obj,
            q_wxyz_world_object,
            obj - tip,
            self.target - obj,
        )

    def success(self, env: Env) -> torch.Tensor:
        """The object is within 25 mm of its goal while the arm is stationary."""
        gap = (self.target - env.sim.entity("object").data.root_link_pos_w).norm(dim=1)
        return (gap <= PICK.radius) & (env.sim.entity("panda_").data.joint_vel[:, :7].abs().amax(dim=1) <= 0.2)

    def reward(self, env: Env) -> torch.Tensor:
        """Reward approach, grasp, transport and settling at the goal."""
        mjm = env.sim.mjm
        tcp_id, left, right = (mjm.body(n).id for n in ("panda_hand_tcp", "panda_leftfinger", "panda_rightfinger"))
        obj = env.sim.entity("object").data.root_link_pos_w
        tcp = env.sim.data.torch.xpos[:, tcp_id]
        grasp = panda_grasped(env.sim, left, right, "left_force", "right_force", PICK.grasp_alignment)
        gap = (self.target - obj).norm(dim=1)
        speed = env.sim.entity("panda_").data.joint_vel[:, :7]
        placed = gap <= PICK.radius
        score = 1 - (5 * (obj - tcp).norm(dim=1)).tanh()
        score += grasp * (2 - (5 * gap).tanh())
        score += grasp * placed * (2 - (5 * speed.norm(dim=1)).tanh())
        return torch.where(placed & (speed.abs().amax(dim=1) <= 0.2), 6.0, score)


PANDA_PICK_YCB = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=build_scene,
    devices={"arm": PandaDriver},
    actions=Action(joint_targets, device="arm", clip=1.0),
    components={"pick": PickTarget},
    observations={"policy": [Observation(PickTarget.state)]},
    rewards={"task": Reward(PickTarget.reward, weight=1 / DT)},
    terminations={"success": Termination(PickTarget.success), "timeout": Termination.after_steps(50)},
    resets={"model": Reset(PickTarget.select), "sim": Reset(mdp.reset_sim), "table": Reset(PickTarget.sample)},
)

PANDA_PICK_YCB_RGB = replace(
    PANDA_PICK_YCB,
    scene=Build(build_scene, pixels=True),
    cameras={"camera": RenderConfig("table_camera"), "wrist": RenderConfig("wrist_camera")},
    observations={
        **PANDA_PICK_YCB.observations,
        "rgb_base": [Observation(mdp.rgb)],
        "rgb_wrist": [Observation(mdp.rgb, camera="wrist")],
    },
)


__all__ = ["PANDA_PICK_YCB", "PANDA_PICK_YCB_RGB"]
