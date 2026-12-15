"""Reorient: a palm-up hand turns a cube to goal after goal on MuJoCo Warp worlds; `REORIENT` is its config."""

import functools
import math
from typing import Dict, Literal, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.assets.robots import end_effectors
from robokit.env import Action, Component, Env, EnvConfig, Event, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, Sim, SimDriver, build_sim, mjcf_scene
from robokit.xform.warp.torch_wrappers import (
    quaternion_invert,
    quaternion_multiply,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
)


DT = 0.05  # s per policy action
PHYSICS = SceneConfig(
    timestep=0.01, integrator=mujoco.mjtIntegrator.mjINT_EULER, iterations=5, ls_iterations=8, ccd_iterations=10
)
LEAP = {  # the LEAP hand's home (rad: index, middle, ring (mcp, rot, pip, dip), thumb), mount and fingertip pads
    "home": [0.8, 0.0, 0.8, 0.8] * 3 + [0.8, 0.8, 0.8, 0.0],
    "T_world_base": (0.0318, 0.0075, -0.0272, 0.0, 0.8184, 0.0, 0.5746),  # palm up, fingers along +x
    "pads": ("th_tip", "if_tip", "mf_tip", "rf_tip"),
}


MOVED: Dict[str, Tuple[Tuple[float, ...], ...]] = {
    "sharpa": ((0.030817518801754155, 0.011237755697374426, -0.00878697062138866), (0.011912942199606041, 0.7879028541104457, 0.006199478063801292, 0.6156531009947882), (0.7880842318677935, -0.19647958734597637, 0.22058113347284802, -0.3491, 0.129186423942798, 1.1406179085164605, -0.21274736720509813, 0.4513746305306299, 0.2068978863826887, 1.1769389936362378, 0.050494992395123894, 0.4643641063740436, 0.21100944719627787, 1.2762336438339155, 0.2904171031144678, 0.24685251845166434, 0.042950175613001254, 0.060192239478431775, 1.0345054847160937, 0.3491, 9.568093117806598e-08, 3.184523151844587e-07)),
    "wuji": ((0.033617626737733664, 0.00314054831926398, 0.0021137180288802486), (0.5641408290568227, 0.4225546168434382, -0.4206966534995856, -0.5711453812381097), (0.7967637269757434, -0.7250769605384426, -0.028062056607763102, -0.010034419564559693, 1.15690501667045, -0.266905911922861, 0.5849780498552548, 0.2937625708133923, 1.356116330711539, 0.14013955183301707, 0.4223134708487991, 0.1754488447555148, 1.3805232072195943, 0.4705965525790905, 0.1366745466817473, 0.028499366589073927, 0.40000117397605595, 1.510324949549613e-06, 4.572473031316804e-06, -5.812417569472927e-07)),
    "xhand": ((0.023037599479918555, -0.03517271272190701, -0.01826403373082791), (0.5962641018339881, 0.6181520246103999, -0.29132491220397494, -0.4212920493713562), (0.9538300524618535, 0.44573447155416945, 0.4461733023781562, 0.175, 1.3333498054365918, 0.3314423150034145, 1.069532271569551, 0.532461269632222, 0.99611125637457, 0.03816552310942001, 0.4, 0.0)),
}  # fmt: skip
"""The LEAP hand's home on each other hand: root position, wxyz, joints; tips and knuckles on its."""


@functools.lru_cache(maxsize=None)
def _home(hand: str) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """The hand's home joints and 7D mount: the LEAP hand's, else its fingertips moved onto the LEAP hand's."""
    if hand == "leap":
        return tuple(LEAP["home"]), LEAP["T_world_base"]
    pos, quat, q = (np.array(x) for x in MOVED[hand])
    return tuple(q.tolist()), tuple(np.r_[pos, quat].tolist())


def _randomize_stiffness(sim: Sim, rng: np.random.Generator):
    """Scale each position servo's kp, and its bias's -kp, by one draw from 0.8 to 1.2."""
    gain, bias = sim.model.actuator_gainprm.numpy(), sim.model.actuator_biasprm.numpy()
    gain[:, :, 0] *= rng.uniform(0.8, 1.2, gain.shape[:2])
    bias[:, :, 1] = -gain[:, :, 0]
    sim.model.actuator_gainprm.assign(gain)
    sim.model.actuator_biasprm.assign(bias)


def _setup(sim: Sim):
    """Randomize one fingertip friction for all of them, the cube's inertia and center of mass, the hand's dynamics."""
    mjm = sim.mjm
    hand = end_effectors.NAMES[int(mjm.numeric("reorient/hand").data[0])]
    h, robot, cube = (
        end_effectors.hand_module(hand),
        sim.entity("robot"),
        sim.entity("cube"),
    )  # the hand: no root, every actuator its own in order
    joints = len(robot.joint_names)
    tips = {mjm.body(f"robot/{h.DEX_TIPS_RIGHT[f][0]}").id for f in end_effectors.fingers(h)}
    pads = (  # the LEAP hand's pads, else every colliding geom on a fingertip
        [next(g for g in range(mjm.ngeom) if mjm.geom(g).name.startswith(f"robot/{pad}_")) for pad in LEAP["pads"]]
        if hand == "leap"
        else [g for g in range(mjm.ngeom) if mjm.geom_bodyid[g] in tips and (mjm.geom_contype[g] or mjm.geom_conaffinity[g])]
    )  # fmt: skip
    sim.set_random("geom_friction", (pads, 0), 0.5, 1.0)
    sim.set_random("body_inertia", (cube.root_body,), 0.8, 1.2, scale=True)  # one scale of its three axes
    # the hand's masses and joints
    bodies, dofs = len(robot.body_ids), (robot.data.joint_v_adr.tolist(),)
    sim.set_random("body_mass", (robot.body_ids,), [0.9] * bodies, [1.1] * bodies, scale=True)
    sim.set_random("dof_frictionloss", dofs, [0.5] * joints, [2.0] * joints, scale=True)
    sim.set_random("dof_armature", dofs, [1.0] * joints, [1.05] * joints, scale=True)
    sim.set_random("dof_damping", dofs, [0.8] * joints, [1.2] * joints, scale=True)
    sim.randomize(_randomize_stiffness, ["actuator_gainprm", "actuator_biasprm"])
    sim.set_random("body_ipos", (cube.root_body,), [-5e-3] * 3, [5e-3] * 3, add=True)  # m; then set_const


def build_scene(hand: str = "leap", physics: SceneConfig = PHYSICS) -> Scene:
    """The hand palm up (its MJCF's own contacts and servos), a cube above it and a goal marker, physics randomized."""
    h = end_effectors.hand_module(hand)
    # --- the hand's MJCF, a site at each fingertip ---
    source = end_effectors.dex_spec(h)  # absolute mesh paths; finger geoms named `*_<finger>_*`
    root = source.body(h.DEX_ROOT_RIGHT)
    root.pos, root.quat = [0, 0, 0], [1, 0, 0, 0]  # the mount is the root's pose
    for f in end_effectors.fingers(h):
        source.body(h.DEX_TIPS_RIGHT[f][0]).add_site(name=f"{f}_tip", pos=h.DEX_TIPS_RIGHT[f][1])
    hand_spec = mujoco.MjSpec()
    source.option = hand_spec.option
    hand_spec.worldbody.add_frame().attach_body(root, "robot/", "")
    # --- the hand palm up, the cube above it, a goal marker, a grasp site ---
    q_home, T_world_base = _home(hand)
    scene_spec = mjcf_scene.build_scene_spec([(hand_spec, T_world_base)], floor=False)
    cube_body = scene_spec.worldbody.add_body(name="cube", pos=[0.11, 0.0, 0.1])
    cube_body.add_freejoint(name="cube")
    cube_body.add_geom(
        name="cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.035] * 3,
        mass=0.108,
        rgba=[0.8, 0.3, 0.2, 1],
        friction=[0.3, 0.05, 0.0001],
    )
    goal_body = scene_spec.worldbody.add_body(name="goal", mocap=True, pos=[0.325, 0.17, 0.0475])
    goal_body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.035] * 3, contype=0, conaffinity=0, rgba=[0.2, 0.6, 0.9, 0.3]
    )
    scene_spec.worldbody.add_site(name="grasp_site", pos=[0.11, 0.0, 0.03])  # 1 cm on and 2 cm under the cube home
    cube_home = [0.1, 0.0, 0.05, 0.810967, -0.00262895, -0.585086, -0.000254303]
    scene_spec.add_key(
        name="home", qpos=[*q_home, *cube_home], ctrl=q_home, mpos=[0.25, 0.16, 0.0], mquat=[1.0, 0.0, 0.0, 0.0]
    )
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    scene_spec.add_numeric(name="reorient/hand", data=[end_effectors.NAMES.index(hand)])  # for `_setup`
    spec = physics.apply(scene_spec)
    nconmax, njmax = (30, 200) if hand == "leap" else (60, 400)  # 5 fingers
    if hand != "leap":  # the cube home 3 cm over where it rests, as on the LEAP hand: clear at any turn
        model = spec.compile()
        cpu, cube_id, nj = build_sim(model, "mujoco", 1, cpu_state=True, key="home"), model.body("cube").id, model.nu
        starts = []
        for x, y in [(0.1, 0.0), (0.1, 0.02), (0.1, -0.02), (0.08, 0.0), (0.12, 0.0), (0.08, 0.02), (0.12, 0.02)]:
            low, high = -0.1, 0.3
            for _ in range(12):  # bisect for the lowest start clear of the hand, its contacts at the pose
                qpos = model.key("home").qpos.copy()
                qpos[nj : nj + 3] = x, y, (low + high) / 2
                cpu.data.qpos.assign(qpos[None])
                cpu.forward()
                c = cpu.contacts()
                touch = bool(((model.geom_bodyid[c["geom"]] == cube_id).any(1) & (c["dist"] < 0)).any())
                low, high = ((low + high) / 2, high) if touch else (low, (low + high) / 2)
            starts.append([x, y, high + 0.005, *cube_home[3:]])
        drop = build_sim(model, "mujoco", len(starts), key="home", nconmax=nconmax, njmax=njmax)  # each start a world
        qpos = drop.data.qpos.numpy()
        qpos[:, nj : nj + 7] = starts
        drop.data.qpos.assign(qpos)
        for _ in range(150):  # 1.5 s
            drop.step()
        qpos, qvel = drop.data.qpos.numpy(), drop.data.qvel.numpy()
        cube_home = starts[0]  # it rests nowhere: clear of the hand over the LEAP hand's spot
        for start, q, v in zip(starts, qpos[:, nj:], qvel[:, nj:]):
            if q[2] > start[2] - 0.055 and np.abs(v).max() < 0.05:  # at rest on the hand
                cube_home = [*q[:2], q[2] + 0.03, *q[3:7]]
                break
        spec.key("home").qpos = [*q_home, *cube_home]
        spec.site("grasp_site").pos = np.add(cube_home[:3], [0.01, 0.0, -0.02])
    return Scene(spec, setup=_setup, torch_stream=True, key="home", nconmax=nconmax, njmax=njmax)


class Goal(Component):
    """A reset and the goal (the mocap marker): the cube's angle to it, once reached spinning on; the step's `rewards`.

    Args:
        threshold: The angle to the goal that reaches it (rad).
        joint_noise: A reset's joints' std about home (rad).
        cube_offset: A reset's cube position about home, U(-`cube_offset`, `cube_offset`) per axis (m).
    """

    def __init__(
        self,
        env: Env,
        target: mdp.DeltaTarget,
        threshold: float = 0.1,
        joint_noise: float = 0.1,
        cube_offset: float = 0.01,
    ):
        n, device = env.num_envs, env.device
        self.robot, self.cube = env.sim.entity("robot"), env.sim.entity("cube")
        self.grasp_site = env.sim.mjm.site("grasp_site").id
        """The grasp site's id: on the world, above the palm."""
        self.tips = self.robot.find_sites([f"{f}_tip" for f in end_effectors.FINGERS])
        """Each fingertip's site in the hand, thumb first."""
        self.target, self.threshold = target, threshold
        self.joint_noise, self.cube_offset = joint_noise, cube_offset
        self.q_wxyz_world_goal = env.sim.data.torch.mocap_quat[:, 0]  # a view: the marker's orientation
        self.q_wxyz_world_shown_goal = self.q_wxyz_world_goal.clone()  # the observations': the one the rewards scored
        self.spin = torch.zeros(n, 3, device=device)  # rad/s
        self.angle_error = torch.zeros(n, device=device)  # rad
        self.success, self.fell = torch.zeros(2, n, dtype=torch.bool, device=device)
        self.rewards = {name: torch.zeros(n, device=device) for name in ("orientation", "position", "energy")}

    @torch.compile
    def sample(self, env: Env, mask: torch.Tensor):
        """Masked writes: the hand near home with its targets on it, the cube near home turned at random, a goal."""
        robot, cube, data, n, device = self.robot, self.cube, env.sim.data.torch, env.num_envs, env.device
        m, target = mask[:, None], self.target
        q_wxyz_cube, q_wxyz_goal = self.random_rotations(n, device), self.random_rotations(n, device)
        # the hand: the joints near home, their targets on them, nothing moving
        hand = robot.data.default_joint_pos + self.joint_noise * torch.randn(n, len(robot.joint_ids), device=device)
        hand = hand.clamp(target.low, target.high)
        robot.write_joint_state_to_sim(hand, torch.zeros_like(hand), mask)
        env.devices["hand"].send_command(torch.where(m, hand, robot.data.joint_pos_target))
        data.qacc_warmstart.copy_(torch.where(m, 0.0, data.qacc_warmstart))
        # the cube: near its home position, turned at random, at rest; the goal: turned at random
        cube_pos = cube.data.default_root_state[:3] + self.cube_offset * (2 * torch.rand(n, 3, device=device) - 1)
        cube.write_root_link_pose_to_sim(torch.cat([cube_pos, q_wxyz_cube], 1), mask)
        cube.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device), mask)
        data.mocap_quat[:, 0] = torch.where(m, q_wxyz_goal, data.mocap_quat[:, 0])

    @torch.compile
    def step(self, env: Env):
        """Score the goal and the step, then show the goal and spin it on: 1 to 5 rad/s once reached, 20% slower."""
        data, cube = env.sim.data.torch, self.cube
        q_wxyz_world_cube = data.xquat[:, cube.root_body]  # one substep stale
        q_wxyz_error = quaternion_multiply(q_wxyz_world_cube, quaternion_invert(self.q_wxyz_world_goal))
        self.angle_error.copy_(quaternion_to_axis_angle(q_wxyz_error).norm(dim=1))  # in place: CUDA graphs replay it
        self.success.copy_(self.angle_error < self.threshold)
        palm, cube_pos = data.site_xpos[:, self.grasp_site], cube.data.root_link_pos_w
        rewards = {
            "orientation": 1 - 0.9 * (self.angle_error - 0.2).clamp(min=0.0) / math.pi,  # 1 within 0.2 rad, 0.1 at pi
            "position": mdp.near((palm - cube_pos).norm(dim=1), 0.02, 0.05),  # 1 within 2 cm of the grasp site
            # the joints' speeds times their actuator forces, summed
            "energy": (self.robot.data.joint_vel.abs() * data.actuator_force.abs()).sum(1),
        }
        for name, value in rewards.items():
            self.rewards[name].copy_(value)
        # fell: the cube below the palm (5 cm under the world origin), or the state non-finite
        self.fell.copy_((cube_pos[:, 2] < -0.05) | ~data.qpos.isfinite().all(1) | ~data.qvel.isfinite().all(1))
        self.q_wxyz_world_shown_goal.copy_(self.q_wxyz_world_goal)
        spin = 1.0 + 4.0 * torch.rand(env.num_envs, 3, device=env.device)
        self.spin.copy_(torch.where(self.success[:, None], spin, 0.8 * self.spin))
        speed = self.spin.norm(dim=1, keepdim=True)
        half_angle = speed * env.dt  # half of the 2-step rotation integrated per step
        q_wxyz_turn = torch.cat([half_angle.cos(), self.spin / speed.clamp(min=1e-9) * half_angle.sin()], 1)
        q_wxyz_world_goal = quaternion_multiply(self.q_wxyz_world_goal, q_wxyz_turn)
        self.q_wxyz_world_goal.copy_(q_wxyz_world_goal / q_wxyz_world_goal.norm(dim=1, keepdim=True))

    def reset(self, mask: torch.Tensor):
        m = mask[:, None]
        self.q_wxyz_world_shown_goal.copy_(torch.where(m, self.q_wxyz_world_goal, self.q_wxyz_world_shown_goal))
        self.spin.masked_fill_(m, 0.0)

    def reward(self, env: Env, name: Literal["orientation", "position", "energy"]) -> torch.Tensor:
        """The step's reward `name`: `Reward(Goal.reward, weight=..., name=...)`."""
        return self.rewards[name]

    def ended(self, env: Env) -> torch.Tensor:
        """`fell`: the cube below the palm, or the state non-finite."""
        return self.fell

    def reached(self, env: Env) -> torch.Tensor:
        """`success`: the cube within `threshold` of the goal."""
        return self.success

    @torch.compile
    def fingertips(self, env: Env) -> torch.Tensor:
        """The fingertips from the grasp site, flattened (m), in the world frame: the grasp site's."""
        palm = env.sim.data.torch.site_xpos[:, self.grasp_site]
        return (self.robot.data.site_pos_w[:, self.tips] - palm[:, None]).flatten(1)

    @torch.compile
    def cube_to_palm(self, env: Env) -> torch.Tensor:
        """The grasp site minus the cube's position (m)."""
        return env.sim.data.torch.site_xpos[:, self.grasp_site] - self.cube.data.root_link_pos_w

    @torch.compile
    def rotation_error(self, env: Env) -> torch.Tensor:
        """The cube's exact rotation from the shown goal, its rotation matrix's last 2 rows, flattened."""
        q_wxyz_world_cube = env.sim.data.torch.xquat[:, self.cube.root_body]
        q_wxyz_error = quaternion_multiply(q_wxyz_world_cube, quaternion_invert(self.q_wxyz_world_shown_goal))
        return quaternion_to_matrix(q_wxyz_error)[:, 1:].flatten(1)

    def cube_vel(self, env: Env) -> torch.Tensor:
        """The cube's linear, then angular velocity in the world frame."""
        return self.cube.data.root_link_vel_w

    @staticmethod
    def random_rotations(n: int, device: torch.device) -> torch.Tensor:
        """`(n, 4)` uniform random rotations (Shoemake's)."""
        draw = torch.rand(n, 3, device=device)
        radius_1, radius_2 = (1 - draw[:, 0]).sqrt(), draw[:, 0].sqrt()
        angle_1, angle_2 = 2 * math.pi * draw[:, 1], 2 * math.pi * draw[:, 2]
        return torch.stack(
            [radius_1 * angle_1.sin(), radius_1 * angle_1.cos(), radius_2 * angle_2.sin(), radius_2 * angle_2.cos()],
            -1,
        )


class Tally(Component):
    """The first episode's per-step shares of its reward and goals: over `steps` steps, their means are its totals.

    Args:
        steps: The steps the means run over (`ppo.evaluate`'s).
    """

    def __init__(self, env: Env, goal: Goal, steps: int = 1000):
        self.goal, self.steps = goal, steps
        self.first = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.value = torch.zeros(2, env.num_envs, device=env.device)
        """The step's shares of the reward and the goals reached."""

    def record(self, env: Env):
        """Add the step's shares while in the first episode: `Event(Tally.record)`."""
        success = self.goal.success.float()
        self.value.copy_(self.steps * torch.stack([env.reward, success]) * self.first)  # in place: CUDA graphs replay
        self.first &= ~(env.terminated | env.truncated)

    def reset(self, mask: torch.Tensor):
        self.first |= mask.all()  # a full reset starts a tally


class Actor(Component):
    """The actor's noisy joints, their target errors, the cube's offset and rotation error, the action before last.

    Args:
        joint: The joints' noise, U(-joint, joint) rad.
        position: The cube position's noise, U(-position, position) m per axis.
        rotation: The cube quaternion's noise, N(0, rotation^2) per entry, then normalized.
    """

    def __init__(self, env: Env, goal: Goal, joint: float = 0.05, position: float = 0.02, rotation: float = 0.1):
        self.goal, self.joint, self.position, self.rotation = goal, joint, position, rotation
        joints = len(goal.robot.joint_ids)
        self.value = torch.zeros(env.num_envs, 2 * joints + 3 + 6 + env.action.shape[1], device=env.device)
        """The last observation, which the critic's starts with."""

    def last(self, env: Env) -> torch.Tensor:
        """`value`: the last observation, which the critic's starts with."""
        return self.value

    @torch.compile
    def observe(self, env: Env) -> torch.Tensor:
        """The actor's observation, kept in `value`: `Observation(Actor.observe)`."""
        robot, data, cube = self.goal.robot.data, env.sim.data.torch, self.goal.cube
        palm_pos = data.site_xpos[:, self.goal.grasp_site]
        joint_pos, cube_pos, q_wxyz = robot.joint_pos, cube.data.root_link_pos_w, data.xquat[:, cube.root_body]
        noisy_joint_pos = joint_pos + self.joint * (2 * torch.rand_like(joint_pos) - 1)
        noisy_cube_pos = cube_pos + self.position * (2 * torch.rand_like(cube_pos) - 1)
        noisy_q_wxyz = q_wxyz + self.rotation * torch.randn_like(q_wxyz)
        noisy_q_wxyz = noisy_q_wxyz / noisy_q_wxyz.norm(dim=1, keepdim=True)
        goal_inverse = quaternion_invert(self.goal.q_wxyz_world_shown_goal)
        rotation_error = quaternion_to_matrix(quaternion_multiply(noisy_q_wxyz, goal_inverse))[:, 1:].flatten(1)
        parts = [noisy_joint_pos, noisy_joint_pos - robot.joint_pos_target, palm_pos - noisy_cube_pos, rotation_error]
        return self.value.copy_(torch.cat([*parts, env.last_action], 1))  # in place: CUDA graphs may replay it


REORIENT = EnvConfig(
    num_envs=4096,
    dt=DT,
    scene=build_scene,
    devices={"hand": SimDriver},
    actions=Action(mdp.DeltaTarget.targets, device="hand", clip=1.0),
    observations={
        "policy": [Observation(Actor.observe)],
        "critic": [  # the actor's, then the exact joints, fingertips, cube pose and velocity
            Observation(Actor.last),
            Observation(mdp.measurement, device="hand"),
            Observation(mdp.joint_vel),
            Observation(Goal.fingertips),
            Observation(Goal.cube_to_palm),
            Observation(Goal.rotation_error),
            Observation(Goal.cube_vel),
        ],
    },
    components={  # needs first; the action's targets each + 0.5 rad x the action
        "action": Use(mdp.DeltaTarget, scale=0.5),
        "action_rate": mdp.ActionRate,
        "goal": Goal,
        "policy/0": Actor,
        "tally": Tally,
    },
    rewards={  # per second, with 100 paid once on success
        "orientation": Reward(Goal.reward, weight=5.0, name="orientation"),
        "position": Reward(Goal.reward, weight=0.5, name="position"),
        "termination": Reward(Goal.ended, weight=-100.0),
        "hand_pose": Reward(mdp.joint_deviation, weight=-0.5),
        "action_rate": Reward(mdp.ActionRate.penalty, weight=-1e-3),
        "energy": Reward(Goal.reward, weight=-1e-3, name="energy"),
        "success": Reward(Goal.reached, weight=100.0 / DT),
    },
    terminations={
        "fell": Termination(Goal.ended),
        "timeout": Termination(mdp.time_out, time_out=True, steps=1000),  # 50 s
    },
    resets={"goal": Reset(Goal.sample)},
    events={"tally": Event(Tally.record)},
)


__all__ = ["REORIENT", "Actor", "Goal", "Tally", "build_scene"]
