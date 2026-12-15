"""Lift one of eight rigid shapes with a Panda at 30 Hz."""

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import trimesh
import warp as wp

from robokit import mdp
from robokit.assets.robots.arms import franka_panda
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.geom.sample_farthest_points import sample_farthest_points
from robokit.sim import MotorDriver, Sim, build_sim, mjcf_scene
from robokit.xform.numpy import quaternion_raw_multiply
from robokit.xform.warp.torch_wrappers import (
    euler_angles_to_matrix,
    matrix_to_quaternion,
    quaternion_apply,
    quaternion_multiply,
)


_HOME = (0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741, 0.04, 0.04)
_BANK_SIZE = 1024
_HISTORY_FIELDS = (4, 7, 9, 9, 9, 14, 6, 192)


def _reset_bank(model: mujoco.MjModel, opening: float, axial: bool, rng: np.random.Generator) -> np.ndarray:
    """Keep pregrasp and unheld starts with clearance from the robot, table and ground."""
    sim, qpos = build_sim(model, "mujoco", 1, cpu_state=True), model.qpos0.copy()
    hand = model.body("robot/panda_hand").id
    object_id = model.geom("object").id
    table, floor = model.geom("table").id, model.geom("floor").id
    links = np.flatnonzero((model.geom_contype != 0) & (model.body_weldid[model.geom_bodyid] != 0))
    links = links[links != object_id]
    radii = model.geom_rbound[links] + model.geom_rbound[object_id]
    arm_range = model.jnt_range[:7]
    pregrasp_q = np.array((2**-0.5, 0, 2**-0.5, 0) if axial else (1, 0, 0, 0))
    candidates = []
    for _ in range(20_000):
        noise = rng.uniform(-0.5, 0.5, 7)
        noise[-1] += rng.uniform(-3.0, 3.0)
        qpos[:7] = np.clip(np.asarray(_HOME[:7]) + noise, *arm_range.T)
        in_hand = rng.random() < 0.75
        qpos[7:9] = opening if in_hand else rng.uniform(0, 0.04)
        if in_hand:
            sim.data.qpos.assign(qpos[None])
            sim.kinematics()
            offset = np.array((*rng.uniform(-0.002, 0.002, 2), 0.1))
            qpos[9:12] = sim.data.xpos.numpy()[0, hand] + sim.data.xmat.numpy()[0, hand] @ offset
            qpos[12:16] = quaternion_raw_multiply(sim.data.xquat.numpy()[0, hand], pregrasp_q)
        else:
            qpos[9:12] = rng.uniform((-0.75, -0.1, 0.35), (-0.35, 0.3, 0.75))
            half = rng.uniform(-np.pi, np.pi, 3) / 2  # intrinsic x, y, z turns, as `mju_euler2Quat`'s "xyz"
            turns = np.c_[np.cos(half), np.diag(np.sin(half))]
            qpos[12:16] = quaternion_raw_multiply(quaternion_raw_multiply(turns[0], turns[1]), turns[2])
        sim.data.qpos.assign(qpos[None])
        sim.kinematics()
        if any(
            sim.geom_distance(int(g), obstacle, 0.02)[0] < 0.02
            for obstacle in (table, floor)
            for g in (*links, object_id)
        ):
            continue
        geom_xpos = sim.data.geom_xpos.numpy()[0]
        nearby = links[np.linalg.norm(geom_xpos[links] - geom_xpos[object_id], axis=1) <= radii]
        if any(sim.geom_distance(int(g), object_id, 0.005)[0] < 0 for g in nearby):
            continue
        candidates.append(qpos.copy())
        if len(candidates) == _BANK_SIZE:
            return np.asarray(candidates)
    raise RuntimeError(f"Found {len(candidates)} clearance-checked starts for the lift shape")


def _setup(sim: Sim) -> None:
    """Randomize the object's mass, the arm's gains and the colliders' friction."""
    model = sim.mjm
    object_body = model.body("object").id
    sim.set_random("body_mass", (object_body,), 0.2, 2.5, scale=True)
    wp.to_torch(sim.model.body_inertia)[:, object_body].add_(0.01)
    sim.set_const()
    sim.set_random("actuator_gainprm", (slice(0, 7), 0), [0.5] * 7, [2.0] * 7, scale=True)
    sim.set_random("actuator_biasprm", (slice(0, 7), 2), [0.5] * 7, [2.0] * 7, scale=True)
    sim.set_random("actuator_biasprm", (7, 2), -3325.0, 0.0, add=True)
    colliders = np.flatnonzero(model.geom_contype & (model.geom_bodyid != 0)).tolist()
    sim.set_random("geom_friction", (colliders, 0), [0.5] * len(colliders), [1.0] * len(colliders))


def build_scene() -> Scene:
    """Eight generated shapes, a scene each, fingertip contacts, and per-shape reset banks and surfaces as numerics."""
    robot_spec = mjcf_scene.build_robot_spec(franka_panda.URDF_PATH, prefix="robot/")
    base = mjcf_scene.build_scene_spec([(robot_spec, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))], timestep=1 / 120)
    base.option.gravity = (0, 0, 0)
    base.option.iterations, base.option.ls_iterations = 12, 12
    for index, joint in enumerate(base.joints):
        stiffness = (600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0, 350.0, 0.0)[index]
        damping = (50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0, 175.0, 0.0)[index]
        effort = (87.0,) * 4 + (12.0,) * 3 + (70.0, 1.0)
        joint.armature = (0.6057, 0.6057, 0.4625, 0.4625, 0.2055, 0.2055, 0.2055, 0.1, 0.1)[index]
        joint.damping[0] = 0.0
        drive = base.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            forcerange=(-effort[index], effort[index]),
        )
        drive.set_to_position(kp=max(stiffness, 1.0), kv=damping)
        drive.gainprm[0], drive.biasprm[1] = stiffness, 0.0
    world = base.worldbody
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(-0.55, 0, 0.235), size=(0.4, 0.75, 0.02),
        rgba=(0.45, 0.33, 0.28, 1.0),
    )  # fmt: skip
    props = world.add_body(name="object", pos=(-0.55, 0.1, 0.35))
    props.add_freejoint(name="object")
    fingers = ("robot/panda_rightfinger", "robot/panda_leftfinger")
    base.body(fingers[0]).add_site(name="right_finger_frame", quat=(0, 0, 0, 1), rgba=(0, 0, 0, 0))
    base.body(fingers[1]).add_site(name="left_finger_frame", rgba=(0, 0, 0, 0))
    boxes = ((0.05, 0.05, 0.05), (0.025, 0.05, 0.05), (0.025, 0.025, 0.05), (0.01, 0.05, 0.05))
    meshes = [trimesh.creation.box(extents=size) for size in boxes]
    meshes.append(trimesh.creation.icosphere(subdivisions=2, radius=0.02))
    meshes.extend(
        trimesh.creation.capsule(radius=r, height=h, count=(16, 16))
        for r, h in ((0.025, 0.10), (0.025, 0.20), (0.01, 0.20))
    )
    scenes, banks, surfaces = [], [], []
    rng = np.random.default_rng(17)
    for index, mesh in enumerate(meshes):
        spec = base.copy()
        mesh_name = f"lift_shape_{index}"
        spec.add_mesh(name=mesh_name, uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
        spec.body("object").add_geom(
            name="object", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, mass=0.2,
            friction=(0.75, 0.005, 0.0001), rgba=(0.12, 0.48, 0.72, 1),
        )  # fmt: skip
        for finger_index, finger in enumerate(fingers):
            mjcf_scene.build_contact_sensor(
                spec, f"grasp_{finger_index}_force",
                (mujoco.mjtObj.mjOBJ_BODY, finger), (mujoco.mjtObj.mjOBJ_GEOM, "object"),
                data=("force",), reduce="netforce",
            )  # fmt: skip
        scenes.append(spec)
        opening = (0.026, 0.026, 0.0135, 0.026, 0.021, 0.026, 0.026, 0.011)[index]
        banks.append(_reset_bank(spec.compile(), opening, index >= 5, rng))
        surfaces.append(trimesh.sample.sample_surface(mesh, 128, seed=rng)[0])
    for spec in scenes:  # every shape's starts and 128 surface points, for `LiftState`
        spec.add_numeric(name="lift/bank", data=np.ravel(banks))
        spec.add_numeric(name="lift/surface", data=np.ravel(surfaces))
    return Scene(scenes, setup=_setup, nconmax=64, njmax=256, step_refresh=True)


def _action(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Supply the nine relative joint targets, with a passive coupled second finger."""
    return 0.1 * action


class LiftState(Component):
    """Sample checked grasp starts and track contact, goal progress and observation history."""

    def __init__(self, env: Env):
        mjm, q = env.sim.mjm, env.sim.data.torch.qpos
        self.bank = q.new_tensor(mjm.numeric("lift/bank").data).reshape(-1, _BANK_SIZE, mjm.nq)
        """Each shape's clearance-checked starts `(shapes, _BANK_SIZE, nq)`, as the scene's MJCF holds them."""
        surfaces = q.new_tensor(mjm.numeric("lift/surface").data).reshape(len(self.bank), 128, 3)
        shape_ids = torch.arange(len(surfaces), device=q.device)
        offsets = 128 * torch.arange(len(surfaces) + 1, device=q.device)
        chosen = sample_farthest_points(surfaces.flatten(0, 1), offsets, shape_ids.new_full((len(surfaces),), 64))
        self.surface = surfaces[shape_ids[:, None], chosen.long()]
        """Each shape's 64 farthest surface points `(shapes, 64, 3)` in its frame."""
        counts = np.bincount(np.arange(env.num_envs) % len(surfaces), minlength=len(surfaces))  # the scenes' worlds
        self.shape = shape_ids.repeat_interleave(torch.as_tensor(counts, device=q.device))
        """Each world's shape."""
        self.moving = np.flatnonzero(mjm.body_weldid > 0)
        self.mass = wp.to_torch(env.sim.model.body_mass)[:, self.moving]
        """The moving bodies' randomized masses `(num_envs, len(moving))`."""
        self.tips = (mjm.site("left_finger_frame").id, mjm.site("right_finger_frame").id)
        self.history = q.new_zeros((env.num_envs, 5, sum(_HISTORY_FIELDS)))
        deviations = (0.03, 0.0, 0.0, 0.1, 0.2, 0.01, 0.0, 0.01)
        self.noise = q.new_tensor([sigma for width, sigma in zip(_HISTORY_FIELDS, deviations) for _ in range(width)])
        self.goal = q.new_zeros((env.num_envs, 7))
        self.goal_base, self.goal_span = q.new_tensor(((0.3, -0.25, 0.55), (0.4, 0.5, 0.4))).unbind(0)
        self.remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.best = q.new_full((env.num_envs,), torch.inf)
        self.reached = torch.zeros_like(self.remaining, dtype=torch.bool)
        self.ended = torch.zeros_like(self.reached)
        self.value = torch.zeros_like(self.best)
        self.start = torch.zeros_like(self.remaining)
        self.visits, self.successes = q.new_zeros((2, *self.bank.shape[:2])).unbind(0)
        self.difficulty = torch.zeros_like(self.value)
        self.gravity = q.new_zeros(())
        self.base_rotation = q.new_tensor((0, 0, 0, -1))
        self.base_axes = q.new_tensor((-1, -1, 1))
        self.speed_limits = q.new_tensor((40.0,) * 4 + (50.0,) * 3)

    def command(self, mask: torch.Tensor):
        """Sample a goal and a command interval of four to six seconds."""
        t = self.goal_base + torch.rand_like(self.goal[:, :3]) * self.goal_span
        angles = (2.0 * torch.rand_like(t) - 1.0) * torch.pi
        angles[:, 2] = 0
        q_wxyz = matrix_to_quaternion(euler_angles_to_matrix(angles))
        self.goal.copy_(torch.where(mask[:, None], torch.cat((t, q_wxyz), dim=1), self.goal))
        ttl = torch.randint(120, 181, self.remaining.shape, device=self.remaining.device)
        self.remaining.copy_(torch.where(mask, ttl, self.remaining))
        self.best.masked_fill_(mask, torch.inf)

    def sample(self, env: Env, mask: torch.Tensor):
        """Sample valid starts for selected worlds, favoring starts with intermediate success frequency."""
        data = env.sim.data.torch
        if not data.qpos.is_cuda and not mask.any():
            return
        ended = mask & (env.steps > 0)
        shape = self.shape
        first = shape * _BANK_SIZE
        slot = first + self.start
        self.visits.flatten().scatter_add_(0, slot, ended.float())
        self.successes.flatten().scatter_add_(0, slot, (ended & self.reached).float())
        success = (self.successes + 1) / (self.visits + 2)
        weights = 0.01 + 0.5 * (success * (1.0 - success)).sqrt()
        cumulative = weights.flatten().cumsum(0)
        start = torch.where(first == 0, 0.0, cumulative[(first - 1).clamp_min(0)])
        draw = start + torch.rand_like(self.value) * (cumulative[first + _BANK_SIZE - 1] - start)
        picked = (torch.searchsorted(cumulative, draw, right=True) - first).clamp(0, _BANK_SIZE - 1)
        self.start.copy_(torch.where(mask, picked, self.start))
        difficulty = (self.difficulty + torch.where(self.reached, 1.0, -1.0)).clamp(0.0, 10.0)
        self.difficulty.copy_(torch.where(ended, difficulty, self.difficulty))
        self.gravity.copy_(self.difficulty.mean() / 10)
        mdp.reset_sim(env, mask)
        data.qpos.copy_(torch.where(mask[:, None], self.bank[shape, self.start], data.qpos))
        data.xfrc_applied[:, self.moving, 2] = -9.81 * self.gravity * self.mass
        env.sim.kinematics()
        self.command(mask)
        self.history.copy_(torch.where(mask[:, None, None], self.frame(env, resetting=True)[:, None], self.history))
        self.reached.masked_fill_(mask, False)
        self.ended.masked_fill_(mask, False)

    def frame(self, env: Env, resetting: bool = False) -> torch.Tensor:
        """Read pose, contact and surface features in the robot's base frame."""
        data = env.sim.data.torch
        root, tips = env.sim.mjm.body("object").id, self.tips
        t_world_obj, q_wxyz_world_obj = data.xpos[:, root], data.xquat[:, root]
        q_wxyz_base_obj = quaternion_multiply(self.base_rotation.expand_as(q_wxyz_world_obj), q_wxyz_world_obj)
        points = self.surface[self.shape]
        surface = t_world_obj[:, None] + quaternion_apply(q_wxyz_world_obj[:, None].expand(-1, 64, -1), points)
        tip_rot = matrix_to_quaternion(data.site_xmat[:, tips])
        q_wxyz_base_tips = quaternion_multiply(self.base_rotation.expand_as(tip_rot), tip_rot)
        tip = torch.cat((data.site_xpos[:, tips] * self.base_axes, q_wxyz_base_tips), dim=-1).clamp(-2.0, 2.0)
        force, action = env.sim.contact("grasp").data.force, env.action
        if resetting:
            force, action = torch.zeros_like(force), torch.zeros_like(action)
        robot = env.sim.entity("robot").data
        frame = mdp.pack_observation(
            env.num_envs, q_wxyz_base_obj, self.goal, action, robot.joint_pos, robot.joint_vel, tip,
            (force * self.base_axes).clamp(-20.0, 20.0), (surface * self.base_axes).clamp(-2.0, 2.0),
        )  # fmt: skip
        return frame + self.gravity * self.noise * (2 * torch.rand_like(frame) - 1)

    def step(self, env: Env):
        """Reward a two-finger grasp and progress toward the commanded position."""
        data = env.sim.data.torch
        position = data.xpos[:, env.sim.mjm.body("object").id]
        distance = (position * self.base_axes - self.goal[:, :3]).norm(dim=1)
        force = env.sim.contact("grasp").data.force.norm(dim=2)
        touch = force > 0.01
        held = touch.all(dim=1)
        progress = (force > 0.1).all(dim=1) & (distance < self.best - 0.0025) & self.best.isfinite()
        self.best.copy_(torch.where(progress | self.best.isinf(), distance, self.best))
        proximity = (data.site_xpos[:, self.tips] - position[:, None]).norm(dim=2).amax(dim=1)
        reach = (1 - (proximity / 0.4).tanh()) * torch.where((force > 1.0).all(dim=1), 1.0, 0.1)
        success = held * (1 - (distance / 0.05).tanh()).square()
        self.reached.logical_or_(held & (distance < 0.05))
        velocity = env.sim.entity("robot").data.joint_vel
        fast = (velocity[:, :7].abs() > self.speed_limits).any(dim=1)
        x, y, z = position.unbind(1)
        outside = (x < -1.5) | (x > 0.5) | (y.abs() > 2) | (z < 0.3 * (1 - self.gravity)) | (z > 2)
        self.ended.copy_(fast | outside | mdp.diverged(env))
        penalty = (0.0001 + 0.0999 * self.gravity) * (mdp.action_rate_l2(env) + velocity.square().sum(1))
        self.value.copy_(
            0.75 * held + 0.1 * touch.float().mean(1) + 0.05 * reach + 5 * progress + 10 * success
            - 0.01 * env.action.square().sum(1) - penalty - 50 * fast,
        )  # fmt: skip
        self.remaining.sub_(1)
        self.command(self.remaining <= 0)
        self.history.copy_(torch.roll(self.history, -1, dims=1))
        self.history[:, -1] = self.frame(env)

    def observe(self, env: Env) -> torch.Tensor:
        """Join object, target, proprioception and point-cloud histories in observation order."""
        return mdp.pack_observation(env.num_envs, *self.history.split(_HISTORY_FIELDS, dim=2))

    def reward(self, env: Env) -> torch.Tensor:
        """The last step's lift and contact reward."""
        return self.value

    def escaped(self, env: Env) -> torch.Tensor:
        """Whether the object escaped or the arm became unstable."""
        return self.ended


PANDA_OBJECT_LIFT = EnvConfig(
    num_envs=4096,
    dt=1 / 30,
    scene=build_scene,
    devices={"arm": MotorDriver},
    actions=Action(_action, device="arm"),
    observations={group: [Observation(LiftState.observe, pure=True)] for group in ("policy", "critic")},
    components={"lift": LiftState},
    rewards={"lift": Reward(LiftState.reward, weight=1.0)},
    terminations={"escaped": Termination(LiftState.escaped), "timeout": Termination.after_steps(360)},
    resets={"lift": Reset(LiftState.sample)},
    reset_kinematics=False,
)
