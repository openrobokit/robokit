"""Aloha peg insertion: two ALOHA arms lift a socket and a peg and push the peg in, in the air; `ALOHA_PEG`."""

from typing import Literal, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch
import warp as wp

from robokit import mdp
from robokit.assets.robots.assembly import agilex_aloha
from robokit.env import Action, Component, Env, EnvConfig, Event, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, SimDriver, mjcf_scene
from robokit.tasks.gripper.aloha_handover import GAINS, HOME_ARM
from robokit.xform.utils import quaternion_to_matrix


PHYSICS = SceneConfig(timestep=0.0025, impratio=5.0, iterations=10, ls_iterations=10)
WEIGHTS = {
    "left_reward": 1.0,
    "right_reward": 1.0,
    "left_target_qpos": 0.3,
    "right_target_qpos": 0.3,
    "no_table_collision": 0.3,
    "socket_z_up": 0.5,
    "peg_z_up": 0.5,
    "socket_entrance_reward": 4.0,
    "peg_end2_reward": 4.0,
    "peg_insertion_reward": 8.0,
}
"""Each reward's weight in a physics step's reward, the weighted rewards' mean; a control step's sums its steps'."""
SCALE = 1 / (sum(WEIGHTS.values()) * PHYSICS.timestep)  # each weight's factor, as the env's reward is x dt


def build_scene(
    physics: SceneConfig = PHYSICS,
    gains: Tuple[Tuple[float, float], ...] = GAINS,
    home_arm: Tuple[float, ...] = HOME_ARM,
) -> Scene:
    """Two arms facing across a table, a socket open at the front and a peg, in `num_envs` worlds.

    Args:
        config: The task, for its worlds and control step.
        physics: The physics (`SceneConfig.apply`).
        gains: Arm joints 1 to 6 and the gripper: position gains (N m/rad, N/m) and joint damping.
        home_arm: Each arm's joints 1 to 6 at home: its gripper 13 cm above x -/+ 0.16 m, pointing down.
    """
    robots = []
    for side, T_world_base in (
        ("left", (-0.469, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)),
        ("right", (0.469, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)),
    ):
        arm_spec = mjcf_scene.build_robot_spec(agilex_aloha.MJCF_PATH, prefix=f"{side}/", body="fr_link1")
        base = arm_spec.body(f"{side}/fr_link1")
        base.pos = [0.0, 0.0, 0.0]
        base.quat = [1.0, 0.0, 0.0, 0.0]
        robots.append((arm_spec, T_world_base))
    scene_spec = mjcf_scene.build_scene_spec(robots, floor=False)
    table = scene_spec.worldbody.add_body(name="table", pos=[0, 0, -0.05])
    table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.61, 0.37, 0.05], rgba=[0.6, 0.5, 0.4, 1.0])
    for actuator in list(scene_spec.actuators):  # the MJCF's, replaced below
        scene_spec.delete(actuator)
    for side in ("left", "right"):
        for body in scene_spec.bodies:
            if body.name.startswith(f"{side}/"):
                body.gravcomp = 1.0
                for geom in body.geoms:
                    geom.contype = 0
                    geom.conaffinity = int(body.name[-1] in "678")  # only the gripper collides
        for i, (kp, damping) in enumerate(gains, 1):  # joint position actuators
            joint = scene_spec.joint(f"{side}/fr_joint{i}")
            joint.damping = [damping, 0.0, 0.0]
            joint.armature = 0.01
            scene_spec.add_actuator(
                name=f"{side}/joint{i}",
                target=joint.name,
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                gainprm=[kp, *[0.0] * 9],
                biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                biasprm=[0.0, -kp, *[0.0] * 8],
                ctrlrange=joint.range,
                ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
            )
        finger = scene_spec.joint(f"{side}/fr_joint8")
        finger.damping = [gains[-1][1], 0.0, 0.0]
        finger.armature = 0.01
        scene_spec.add_equality(
            type=mujoco.mjtEq.mjEQ_JOINT,
            objtype=mujoco.mjtObj.mjOBJ_JOINT,
            name1=finger.name,
            name2=f"{side}/fr_joint7",
            data=[0.0, 1.0, *[0.0] * 10],  # the second finger follows the first
        )
        scene_spec.body(f"{side}/fr_link6").add_site(name=f"{side}/gripper", pos=[0.135, 0.0, 0.0])
        scene_spec.body(f"{side}/fr_link6").first_geom().name = f"{side}/gripper"
        for link in (7, 8):  # each finger's table contact
            scene_spec.body(f"{side}/fr_link{link}").first_geom().name = f"{side}/finger{link}"
            mjcf_scene.build_contact_sensor(
                scene_spec,
                f"table_{side}/finger{link}_found",
                (mujoco.mjtObj.mjOBJ_GEOM, "table"),
                (mujoco.mjtObj.mjOBJ_GEOM, f"{side}/finger{link}"),
                reduce="mindist",
            )
    peg_home = (0.136, 0.0, 0.0108, 1.0, 0.0, 0.0, 0.0)
    peg = scene_spec.worldbody.add_body(name="peg", pos=peg_home[:3])
    peg.add_freejoint(name="peg")
    peg.add_geom(
        name="peg",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.048, 0.01, 0.01],
        mass=0.044,
        rgba=[1.0, 0.0, 0.0, 1.0],
        friction=[1.0, 0.05, 0.001],
    )
    peg.add_site(name="peg_end1", pos=[0.048, 0.0, 0.0])
    peg.add_site(name="peg_end2", pos=[-0.048, 0.0, 0.0])
    socket_home = (-0.147, 0.0, 0.0228, 1.0, 0.0, 0.0, 0.0)
    socket = scene_spec.worldbody.add_body(name="socket", pos=socket_home[:3])
    socket.add_freejoint(name="socket")
    walls = {
        "B": ((0, 0, -0.02), (0.048, 0.022, 0.002)),
        "T": ((0, 0, 0.02), (0.048, 0.022, 0.002)),
        "L": ((0, -0.02, 0), (0.048, 0.002, 0.018)),
        "R": ((0, 0.02, 0), (0.048, 0.002, 0.018)),
    }
    for name, (pos, size) in walls.items():
        socket.add_geom(
            name=f"socket-{name}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=pos,
            size=size,
            mass=0.016,
            rgba=[0.2, 0.4, 0.9, 1.0],
        )
    socket.add_geom(
        name="wall",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.044, 0, 0],
        size=[0.004, 0.018, 0.018],
        mass=0.006,
        rgba=[1.0, 0.0, 0.0, 1.0],
    )
    socket.add_site(name="socket_entrance", pos=[0.048, 0.0, 0.0])
    socket.add_site(name="socket_rear", pos=[0.0, 0.0, 0.0])
    for geom in [*socket.geoms, scene_spec.geom("peg")]:
        geom.condim = 4
        geom.solref = [0.01, 1.0]
        geom.friction = [1.0, 0.05, 0.001]
    arm_home = [*home_arm, 0.037, 0.037]  # m: fingers open
    arm_ctrl = [*home_arm, 0.037]
    home_qpos = [*arm_home, *arm_home, *peg_home, *socket_home]  # the arms, the peg, the socket
    scene_spec.add_key(name="home", qpos=home_qpos, ctrl=[*arm_ctrl, *arm_ctrl])
    return Scene(
        physics.apply(scene_spec), torch_stream=True, key="home", njmax=256, nconmax=32
    )  # entities "left" and "right"; contacts "table"


class Peg(Component):
    """A physics step's rewards, by `WEIGHTS`' names (`rewards`), and the peg inserted (`inserted`).

    Args:
        socket_goal: Where the socket is to be lifted (m).
        peg_goal: Where the peg is to be lifted (m).
    """

    def __init__(
        self,
        env: Env,
        socket_goal: Tuple[float, float, float] = (-0.05, 0.0, 0.15),
        peg_goal: Tuple[float, float, float] = (0.05, 0.0, 0.15),
    ):
        mjm, n, device = env.sim.mjm, env.num_envs, env.device
        self.arms = {side: env.sim.entity(side) for side in ("left", "right")}
        self.grippers = tuple(arm.find_sites(["gripper"])[0] for arm in self.arms.values())
        """The left and right gripper sites' indices in their arms."""
        self.bodies = {name: mjm.body(name).id for name in ("socket", "peg")}
        self.sites = tuple(mjm.site(name).id for name in ("socket_entrance", "socket_rear", "peg_end2"))
        """The socket's entrance and rear and the peg's end: site ids."""
        self.goals = {"socket": torch.tensor(socket_goal, device=device), "peg": torch.tensor(peg_goal, device=device)}
        """Where the socket and the peg are to be lifted (m), by body."""
        self.rewards = {name: torch.zeros(n, device=device) for name in WEIGHTS if name != "no_table_collision"}
        self.inserted = torch.zeros(n, dtype=torch.bool, device=device)

    def reward(
        self,
        env: Env,
        name: Literal[
            "left_reward",
            "right_reward",
            "left_target_qpos",
            "right_target_qpos",
            "socket_z_up",
            "peg_z_up",
            "socket_entrance_reward",
            "peg_end2_reward",
            "peg_insertion_reward",
        ],
    ) -> torch.Tensor:
        """The step's reward `name`."""
        return self.rewards[name]

    def is_inserted(self, env: Env) -> torch.Tensor:
        """The peg inserted."""
        return self.inserted

    @torch.compile
    def state(self, env: Env) -> torch.Tensor:
        """Joints, grippers, socket and peg, the socket's mouth, the peg's end, the socket's and the peg's z rows."""
        data, socket, peg = env.sim.data.torch, self.bodies["socket"], self.bodies["peg"]
        entrance, _, peg_end = self.sites
        z_row = quaternion_to_matrix(data.xquat)[:, :, 2, :]  # each body's
        values = [
            data.qpos,
            data.qvel,
            self.arms["left"].data.site_pos_w[:, self.grippers[0]],
            data.xpos[:, socket],
            self.arms["right"].data.site_pos_w[:, self.grippers[1]],
            data.xpos[:, peg],
            data.site_xpos[:, entrance],
            data.site_xpos[:, peg_end],
            z_row[:, socket],
            z_row[:, peg],
        ]
        return torch.cat(values, 1)

    @torch.compile
    def step(self, env: Env):
        data = env.sim.data.torch
        grasp = []
        for i, side in enumerate(("left", "right")):  # the left gripper near the socket, the right one near the peg
            gripper = self.arms[side].data.site_pos_w[:, self.grippers[i]]
            body = self.bodies[("socket", "peg")[i]]
            grasp.append(mdp.near((data.xpos[:, body] - gripper).norm(dim=1), 0.001, 0.3))
        rewards = {"left_reward": grasp[0], "right_reward": grasp[1]}
        for side in ("left", "right"):  # joints 1 to 6 near home (1 within 0.01 rad, 0.1 at 2 past), both grasps
            arm = self.arms[side].data
            offset = (arm.joint_pos[:, :6] - arm.default_joint_pos[:6]).norm(dim=1)
            rewards[f"{side}_target_qpos"] = 0.1 ** (((offset - 0.01).clamp(min=0.0) / 2.0) ** 2) * grasp[0] * grasp[1]
        for body, name in (("socket", "socket_entrance_reward"), ("peg", "peg_end2_reward")):  # near its goal, upright
            near_goal = mdp.near((self.goals[body] - data.xpos[:, self.bodies[body]]).norm(dim=1), 0.01, 0.15)
            rewards[name] = near_goal
            rewards[f"{body}_z_up"] = (
                mdp.near(1.0 - quaternion_to_matrix(data.xquat[:, self.bodies[body]])[:, 2, 2], 0.01, 0.03) * near_goal
            )
        # the peg's end on the socket's axis (within 5 mm), near its middle (the mouth: 4.8 cm)
        entrance, rear, peg_end = (data.site_xpos[:, site] for site in self.sites)
        axis = entrance - rear
        along = ((peg_end - rear) * axis).sum(1, keepdim=True) / ((axis * axis).sum(1, keepdim=True) + 1e-6)
        aligned, depth = (peg_end - rear - along * axis).norm(dim=1) < 0.005, (peg_end - rear).norm(dim=1)
        rewards["peg_insertion_reward"] = mdp.near(depth, 0.001, 0.1) * aligned
        for name, value in rewards.items():  # in place, as all state: CUDA graphs may replay the step
            self.rewards[name].copy_(value)
        self.inserted.copy_(aligned & (depth < 0.04))


class FirstInsertion(mdp.FirstEpisode):
    """`mdp.FirstEpisode`, a success: the peg inserted."""

    def __init__(self, env: Env, peg: Peg):
        super().__init__(env, success=peg.is_inserted)


def scatter(env: Env, mask: torch.Tensor, spread: float = 0.1):
    """The keyframe's state, the socket and the peg each moved up to `spread` m in x and y."""
    env.sim.reset(wp.from_torch(mask))
    qpos, mjm = env.sim.data.torch.qpos, env.sim.mjm
    for joint in ("socket", "peg"):
        q_adr = int(mjm.joint(joint).qposadr[0])
        offset = spread * (2 * torch.rand(env.num_envs, 2, device=env.device) - 1)
        qpos[:, q_adr : q_adr + 2] += mask[:, None] * offset


ALOHA_PEG = EnvConfig(
    num_envs=1024,
    dt=0.005,  # 2 physics steps
    scene=build_scene,
    devices={"arms": SimDriver},  # every actuator: the left arm's, then the right's
    actions=Action(mdp.DeltaTarget.targets, device="arms"),
    observations={"policy": [Observation(Peg.state)], "critic": [Observation(Peg.state)]},
    components={
        "action": Use(mdp.DeltaTarget, scale=0.01),  # 5 mm (or mrad) per physics step
        "peg": Peg,
        "first_episode": FirstInsertion,
    },
    rewards={  # `Peg`'s rewards and the fingers off the table
        "left_reward": Reward(Peg.reward, weight=WEIGHTS["left_reward"] * SCALE, name="left_reward"),
        "right_reward": Reward(Peg.reward, weight=WEIGHTS["right_reward"] * SCALE, name="right_reward"),
        "left_target_qpos": Reward(Peg.reward, weight=WEIGHTS["left_target_qpos"] * SCALE, name="left_target_qpos"),
        "right_target_qpos": Reward(Peg.reward, weight=WEIGHTS["right_target_qpos"] * SCALE, name="right_target_qpos"),
        "no_table_collision": Reward(
            mdp.contact, weight=WEIGHTS["no_table_collision"] * SCALE, sensor="table", none=True
        ),
        "socket_z_up": Reward(Peg.reward, weight=WEIGHTS["socket_z_up"] * SCALE, name="socket_z_up"),
        "peg_z_up": Reward(Peg.reward, weight=WEIGHTS["peg_z_up"] * SCALE, name="peg_z_up"),
        "socket_entrance_reward": Reward(
            Peg.reward, weight=WEIGHTS["socket_entrance_reward"] * SCALE, name="socket_entrance_reward"
        ),
        "peg_end2_reward": Reward(Peg.reward, weight=WEIGHTS["peg_end2_reward"] * SCALE, name="peg_end2_reward"),
        "peg_insertion_reward": Reward(
            Peg.reward, weight=WEIGHTS["peg_insertion_reward"] * SCALE, name="peg_insertion_reward"
        ),
    },
    terminations={
        "diverged": Termination(mdp.diverged),
        "out_of_bounds": Termination(mdp.out_of_bounds, keys=("socket", "peg"), floor=None),
        "timeout": Termination(mdp.time_out, time_out=True, steps=500),  # 2.5 s
    },
    resets={"scatter": Reset(scatter)},
    events={"first_episode": Event(FirstInsertion.record)},
)


__all__ = ["ALOHA_PEG", "PHYSICS", "WEIGHTS", "Peg", "build_scene"]
