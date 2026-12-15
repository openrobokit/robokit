"""Lift and carry diverse rigid shapes with an iiwa and Allegro hand."""

from typing import List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import trimesh
import warp as wp

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.geom.sample_farthest_points import sample_farthest_points
from robokit.sim import MotorDriver, Sim, build_sim
from robokit.tasks.dex.kuka_allegro import ArmHand, scene_spec
from robokit.xform.numpy import axis_angle_to_quaternion, quaternion_raw_multiply
from robokit.xform.warp.torch_wrappers import euler_angles_to_matrix, matrix_to_quaternion, quaternion_apply


_GOAL = ((-0.7, -0.25, 0.55), (0.4, 0.50, 0.40))
_BANK_SIZE = 1024
_HISTORY = 5
_OBSERVATION_FIELDS = ((4, 0.03), (7, 0.0), (23, 0.0), (23, 0.1), (23, 0.2), (35, 0.01), (12, 0.0), (192, 0.01))


def _reset_candidates(
    model: mujoco.MjModel, palms_and_tips: List[str], rng: np.random.Generator
) -> Tuple[List[np.ndarray], List[Tuple[float, float, float]]]:
    """Draw twice the bank size of collision-free starts and measure the hand and goal travel distances."""
    sim = build_sim(model, "mujoco", 1, cpu_state=True)
    qpos, xpos, xmat, geom_xpos = (getattr(sim.data, f).numpy()[0] for f in ("qpos", "xpos", "xmat", "geom_xpos"))
    object_geom, object_q = model.geom("object").id, int(model.joint("object").qposadr[0])
    palm, *tips = [model.body(name).id for name in palms_and_tips]
    table, floor = model.geom("table").id, model.geom("floor").id
    robot = np.array(
        [
            i
            for i in range(model.ngeom)
            if model.geom_contype[i] and model.body(model.geom_bodyid[i]).name.startswith("robot/")
        ],
        dtype=int,
    )
    obstacles = [*robot.tolist(), object_geom]
    radius_sum = model.geom_rbound[robot] + model.geom_rbound[object_geom]
    center = qpos[object_q : object_q + 3]
    goal_center = np.asarray(_GOAL[0]) + 0.5 * np.asarray(_GOAL[1])
    home = np.asarray(ArmHand.home)
    lo, hi = model.jnt_range[model.actuator_trnid[:, 0]].T
    states, distances = [], []
    for _ in range(20_000):
        noise = rng.uniform(-0.5, 0.5, len(home))
        noise[6] = rng.uniform(-3.0, 3.0)
        qpos[: len(ArmHand.home)] = np.clip(home + noise, lo, hi)
        center[:] = rng.uniform((-0.75, -0.1, 0.35), (-0.35, 0.3, 0.75))
        if rng.random() < 0.25:
            sim.kinematics()
            offset = rng.uniform((0.03, -0.04, 0.02), (0.07, 0.04, 0.08))
            center[:] = xpos[palm] + xmat[palm] @ offset
        qx, qy, qz = axis_angle_to_quaternion(np.diag(rng.uniform(-np.pi, np.pi, 3)))  # intrinsic x, y, z turns
        qpos[object_q + 3 : object_q + 7] = quaternion_raw_multiply(quaternion_raw_multiply(qx, qy), qz)
        sim.kinematics()
        if any(sim.geom_distance(g, table, 0.02)[0] < 0.02
               or sim.geom_distance(g, floor, 0.02)[0] < 0.02 for g in obstacles):  # fmt: skip
            continue
        delta = geom_xpos[robot] - geom_xpos[object_geom]
        close = robot[(delta**2).sum(1) <= radius_sum**2]
        if any(sim.geom_distance(int(g), object_geom, 0.005)[0] < 0 for g in close):
            continue
        states.append(qpos.copy())
        reach = np.linalg.norm(xpos[[palm, *tips]] - center, axis=1).max()
        distances.append((reach, np.linalg.norm(goal_center - center), 0.0))
        if len(states) == 2 * _BANK_SIZE:
            return states, distances
    raise RuntimeError(
        f"Only {len(states)} collision-free starts found for {model.mesh(model.geom_dataid[object_geom]).name}"
    )


def _shape_specs() -> Tuple[List[mujoco.MjSpec], List[trimesh.Trimesh], List[str]]:
    """Each shape's scene, its mesh, and the palm and fingertip bodies."""
    base, palm, distal_links = scene_spec("object")
    tips = [f"{link}_tip" for link in distal_links]
    base.delete(base.body("object").geoms[1])
    base.option.timestep = 1 / 240
    base.option.gravity = (0, 0, 0)
    finger_limits = ((-32, 32), (-16, 99), (-16, 99), (-16, 99))
    thumb_limits = ((16, 90), (-19, 66), (-16, 99), (-16, 101))
    for digit_joint, limits in enumerate(np.deg2rad(finger_limits * 3 + thumb_limits)):
        base.joint(f"robot/hand/joint_{digit_joint}.0").range = limits
    for actuator in base.actuators:
        # The position term cancels when a PD target is rebased at every physics substep.
        actuator.biasprm[1] = 0.0
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    base.body("target").geoms[0].type = mujoco.mjtGeom.mjGEOM_SPHERE
    base.body("target").geoms[0].size = (0.05, 0, 0)

    boxes = ((0.05, 0.10, 0.10), (0.05, 0.05, 0.10), (0.025, 0.10, 0.10),
             (0.025, 0.05, 0.10), (0.025, 0.025, 0.10), (0.01, 0.10, 0.10))  # fmt: skip
    capsules = ((0.04, 0.025), (0.04, 0.01), (0.04, 0.10), (0.025, 0.10), (0.025, 0.20), (0.01, 0.20))
    meshes = [trimesh.creation.box(size) for size in boxes]
    meshes += [trimesh.creation.icosphere(subdivisions=2, radius=r) for r in (0.05, 0.025)]
    meshes += [trimesh.creation.capsule(radius=r, height=h, count=(12, 16)) for r, h in capsules]
    meshes += [trimesh.creation.cone(radius=r, height=0.10, sections=24) for r in (0.05, 0.025)]
    scenes = []
    for index, mesh in enumerate(meshes):
        spec = base.copy()
        name = f"lift_object_{index}"
        spec.add_mesh(name=name, uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
        geom = spec.geom("object")
        geom.type, geom.meshname = mujoco.mjtGeom.mjGEOM_MESH, name
        scenes.append(spec)
    return scenes, meshes, [palm, *tips]


def _setup(sim: Sim):
    """Randomize each world's object mass, frictions and drives."""
    model = sim.mjm
    object_body = model.body("object").id
    sim.set_random("body_mass", (object_body,), 0.2, 2.5, scale=True)
    wp.to_torch(sim.model.body_inertia)[:, object_body].add_(0.01)
    sim.set_const()
    colliders = np.flatnonzero(model.geom_contype & (model.geom_bodyid != 0)).tolist()
    sim.set_random("geom_friction", (colliders, 0), [0.5] * len(colliders), [1.0] * len(colliders))
    sim.set_random("actuator_gainprm", (slice(None), 0), [0.5] * model.nu, [2.0] * model.nu, scale=True)
    sim.set_random("actuator_biasprm", (slice(None), 2), [0.5] * model.nu, [2.0] * model.nu, scale=True)
    joints = len(ArmHand.home)
    sim.set_random("dof_frictionloss", (slice(0, joints),), [0.0] * joints, [5.0] * joints, scale=True)
    sim.set_random(
        "dof_armature", (slice(7, joints),), [0.1] * (joints - 7), [1.0] * (joints - 7), log=True, scale=True
    )


def build_scene() -> Scene:
    """The shapes' scenes, the worlds split over them; entities "robot" and "object", contact sensor "grasp"."""
    return Scene(_shape_specs()[0], setup=_setup, step_refresh=True, njmax=128)


def _relative_action(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Supply the actuator's relative displacement in radians."""
    return 0.1 * action


class Lift(Component):
    """Maintain the reset sampler, adaptive difficulty, command, rewards, and observation history."""

    def __init__(self, env: Env):
        model, q = env.sim.mjm, env.sim.data.torch.qpos
        n = env.num_envs
        scenes, meshes, links = _shape_specs()
        counts = np.bincount(np.arange(n) % len(scenes), minlength=len(scenes))  # as `Scene` splits the worlds
        states, descriptors, surfaces = [], [], []
        rng = np.random.default_rng(17)
        for spec, mesh in zip(scenes, meshes):  # each shape's collision-free starts and surface
            bank, spread = _reset_candidates(spec.compile(), links, rng)
            states.append(bank)
            descriptors.extend(spread)
            surfaces.append(trimesh.sample.sample_surface(mesh, 128, seed=rng)[0])
        n_shapes = len(counts)
        ids = torch.arange(n_shapes, device=q.device)
        offsets = torch.arange(n_shapes + 1, device=q.device)
        bank_points = q.new_tensor(np.asarray(descriptors))
        bank_ids = sample_farthest_points(bank_points, 2 * _BANK_SIZE * offsets, ids.new_full((n_shapes,), _BANK_SIZE))
        self.reset_bank = q.new_tensor(np.asarray(states))[ids[:, None], bank_ids.long()]
        """Each shape's `_BANK_SIZE` spread-out collision-free starts `(shapes, _BANK_SIZE, nq)`."""
        surface_points = q.new_tensor(np.asarray(surfaces))
        surface_ids = sample_farthest_points(surface_points.flatten(0, 1), 128 * offsets, ids.new_full((n_shapes,), 64))
        self.surface = surface_points[ids[:, None], surface_ids.long()]
        """Each shape's 64 surface points in its frame."""
        self.shape_ids = ids.repeat_interleave(torch.as_tensor(counts, device=q.device))
        """Each world's shape."""
        self.tips = [model.body(name).id for name in links]
        """The palm and fingertip bodies."""
        self.gravity_bodies = np.flatnonzero(model.body_weldid > 0)
        self.gravity_mass = wp.to_torch(env.sim.model.body_mass)[:, self.gravity_bodies]
        """The moving bodies' masses, which the difficulty's gravity pulls."""
        self.speed_limits = q.new_tensor(ArmHand.speed_limits)
        self.history = q.new_zeros((n, _HISTORY, sum(width for width, _ in _OBSERVATION_FIELDS)))
        self.noise = q.new_tensor([std for width, std in _OBSERVATION_FIELDS for _ in range(width)])
        self.goal_low, self.goal_span = q.new_tensor(_GOAL).unbind()
        self.remaining = torch.zeros(n, dtype=torch.long, device=env.device)
        self.value, self.difficulty = q.new_zeros((2, n)).unbind()
        self.progress = q.new_zeros(())
        self.reached = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.ended = torch.zeros_like(self.reached)
        self.best = q.new_full((n,), torch.inf)
        self.entry = torch.zeros_like(self.remaining)
        bank_shape = self.reset_bank.shape[:2]
        self.visits, self.successes = q.new_zeros((2, *bank_shape)).unbind()

    def command(self, env: Env, mask: torch.Tensor):
        """Sample a position and yaw-free orientation from the workspace goal distribution."""
        data = env.sim.data.torch
        t, q_wxyz = data.mocap_pos[:, 0], data.mocap_quat[:, 0]
        goal = self.goal_low + self.goal_span * torch.rand_like(t)
        roll_pitch_yaw = (2 * torch.rand_like(t) - 1) * torch.pi
        roll_pitch_yaw[:, 2] = 0.0
        rotation = matrix_to_quaternion(euler_angles_to_matrix(roll_pitch_yaw))
        t.copy_(torch.where(mask[:, None], goal, t))
        q_wxyz.copy_(torch.where(mask[:, None], rotation, q_wxyz))
        ttl = torch.randint(120, 181, self.remaining.shape, device=env.device)
        self.remaining.copy_(torch.where(mask, ttl, self.remaining))
        self.best.masked_fill_(mask, torch.inf)

    def initialize(self, env: Env, mask: torch.Tensor):
        """Track completed episodes and reset each masked world from its assigned shape's bank."""
        data = env.sim.data.torch
        if not data.qpos.is_cuda and not mask.any():
            return
        ended = mask & (env.steps > 0)
        shape = self.shape_ids
        first_slot = shape * _BANK_SIZE
        slot = first_slot + self.entry
        self.visits.flatten().scatter_add_(0, slot, ended.float())
        self.successes.flatten().scatter_add_(0, slot, (ended & self.reached).float())
        success_rate = (self.successes + 1) / (self.visits + 2)
        weights = 0.01 + (success_rate * (1 - success_rate)).sqrt()
        cdf = weights.flatten().cumsum(0)
        start = torch.where(first_slot == 0, 0.0, cdf[(first_slot - 1).clamp_min(0)])
        draws = start + torch.rand_like(self.value) * (cdf[first_slot + _BANK_SIZE - 1] - start)
        selected = (torch.searchsorted(cdf, draws, right=True) - first_slot).clamp(0, _BANK_SIZE - 1)
        self.entry.copy_(torch.where(mask, selected, self.entry))
        change = torch.where(self.reached, 1, -1)
        difficulty = (self.difficulty + change).clamp(0, 10)
        self.difficulty.copy_(torch.where(ended, difficulty, self.difficulty))
        progress = self.difficulty.mean() / 10
        self.progress.copy_(torch.where(progress >= 0.1, progress, self.progress))

        mdp.reset_sim(env, mask)
        data.qpos.copy_(torch.where(mask[:, None], self.reset_bank[shape, self.entry], data.qpos))
        data.xfrc_applied[:, self.gravity_bodies, 2] = -9.81 * self.progress * self.gravity_mass
        self.command(env, mask)
        env.sim.kinematics()
        self.history.copy_(torch.where(mask[:, None, None], self.frame(env, resetting=True)[:, None], self.history))
        self.reached.masked_fill_(mask, False)
        self.ended.masked_fill_(mask, False)

    def frame(self, env: Env, resetting: bool = False) -> torch.Tensor:
        """Read an object-centered surface in robot coordinates with joint and fingertip observations."""
        data = env.sim.data.torch
        root = env.sim.entity("object").root_body
        t_world_obj, q_wxyz_world_obj = data.xpos[:, root], data.xquat[:, root]
        points = self.surface[self.shape_ids]
        surface = t_world_obj[:, None] + quaternion_apply(q_wxyz_world_obj[:, None].expand(-1, 64, -1), points)
        tips = self.tips
        hand = torch.cat((data.xpos[:, tips], data.xquat[:, tips]), dim=-1).clamp(-2.0, 2.0)
        force, action = env.sim.contact("grasp").data.force, env.action
        if resetting:
            force, action = torch.zeros_like(force), torch.zeros_like(action)
        robot = env.sim.entity("robot").data
        frame = mdp.pack_observation(
            env.num_envs, q_wxyz_world_obj, data.mocap_pos[:, 0], data.mocap_quat[:, 0], action,
            robot.joint_pos, robot.joint_vel, hand, force.clamp(-20.0, 20.0), surface.clamp(-2.0, 2.0),
        )  # fmt: skip
        return frame + self.progress * self.noise * (2 * torch.rand_like(frame) - 1)

    def step(self, env: Env):
        """Score the hold and object transport, then advance the observation history."""
        data = env.sim.data.torch
        pos = data.xpos[:, env.sim.entity("object").root_body]
        dist = (pos - data.mocap_pos[:, 0]).norm(dim=1)
        force = env.sim.contact("grasp").data.force.norm(dim=2)
        contact = force > 0.01
        held = contact[:, -1] & contact[:, :-1].any(1)
        firm = (force[:, -1] > 0.1) & (force[:, :-1] > 0.1).any(1)
        close = (force[:, -1] > 1.0) & (force[:, :-1] > 1.0).any(1)
        self.reached.logical_or_(held & (dist < 0.05))
        progress = firm & (dist < self.best - 0.0025) & self.best.isfinite()
        self.best.copy_(torch.where(progress | self.best.isinf(), dist, self.best))
        proximity = (data.xpos[:, self.tips] - pos[:, None]).norm(dim=2).amax(dim=1)
        reach = (1 - (proximity / 0.4).tanh()) * torch.where(close, 1.0, 0.1)
        success = held * (1 - (dist / 0.05).tanh()).square()
        too_fast = (env.sim.entity("robot").data.joint_vel.abs() > self.speed_limits).any(dim=1)
        x, y, z = pos.unbind(dim=1)
        outside = (x < -1.5) | (x > 0.5) | (y.abs() > 2.0) | (z < 0.3 * (1 - self.progress)) | (z > 2.0)
        self.ended.copy_(too_fast | outside | mdp.diverged(env))
        self.value.copy_(held + 0.1 * contact.float().mean(1) + 0.05 * reach + 5 * progress + 10 * success
                         - 0.01 * env.action.square().sum(1) - 50 * too_fast)  # fmt: skip
        self.remaining.sub_(1)
        self.command(env, self.remaining <= 0)
        self.history.copy_(torch.roll(self.history, -1, dims=1))
        self.history[:, -1] = self.frame(env)

    def reward(self, env: Env) -> torch.Tensor:
        """The multishape lift score for the current control."""
        return self.value

    def failed(self, env: Env) -> torch.Tensor:
        """Whether the task ended early."""
        return self.ended


def _observe(env: Env) -> torch.Tensor:
    """Join command, proprioception and surface histories for RoboKit's policy and critic."""
    history = env.component(Lift).history
    return mdp.pack_observation(env.num_envs, *history.split([width for width, _ in _OBSERVATION_FIELDS], dim=-1))


KUKA_ALLEGRO_MULTISHAPE_LIFT = EnvConfig(
    num_envs=4096,
    dt=1 / 30,
    scene=build_scene,
    devices={"arm": MotorDriver},
    actions=Action(_relative_action, device="arm"),
    observations={"policy": [Observation(_observe, pure=True)], "critic": [Observation(_observe, pure=True)]},
    rewards={"lift": Reward(Lift.reward, weight=1.0)},
    terminations={"escaped": Termination(Lift.failed), "timeout": Termination.after_steps(360)},
    components={"lift": Lift},
    resets={"lift": Reset(Lift.initialize)},
    reset_kinematics=False,
)

__all__ = ["KUKA_ALLEGRO_MULTISHAPE_LIFT"]
