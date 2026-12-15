"""Aloha handover: two ALOHA arms pass a box between grippers and carry it to a target; `ALOHA_HANDOVER`."""

from typing import Dict, Literal, Mapping, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.assembly import agilex_aloha
from robokit.env import Action, Component, Env, EnvConfig, Event, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SceneConfig, SimDriver, mjcf_scene


PHYSICS = SceneConfig(timestep=0.005, impratio=5.0, iterations=10, ls_iterations=10)
# Arm joints 1 to 6 and the gripper: position gains (N m/rad, N/m) and joint damping
GAINS = ((100.0, 6.0), (150.0, 8.0), (120.0, 6.0), (40.0, 2.0), (20.0, 1.0), (20.0, 1.0), (200.0, 10.0))
# Home: each arm's joints 1 to 6 put its gripper 13 cm above the box (x -/+ 0.16 m), pointing down, fingers open
HOME_ARM = (-0.0138, 1.715, 1.7168, -1.5721, 0.0002, -0.0115)
PotentialCost = Literal["gripper_box", "box_handover", "handover_target", "no_table_collision"]
POTENTIAL: Dict[PotentialCost, float] = {
    "gripper_box": 1.0,
    "box_handover": 4.0,
    "handover_target": 8.0,
    "no_table_collision": 0.3,
}
"""Each reward's weight in the potential."""


def build_scene(
    physics: SceneConfig = PHYSICS,
    gains: Tuple[Tuple[float, float], ...] = GAINS,
    home_arm: Tuple[float, ...] = HOME_ARM,
    grip: float = 0.01,
) -> Scene:
    """Two ALOHA arms facing each other across a table, a 4 x 3 x 6 cm box on it, in `num_envs` worlds.

    Args:
        config: The task, for its worlds and control step.
        physics: The physics (`SceneConfig.apply`).
        gains: Arm joints 1 to 6 and the gripper: position gains (N m/rad, N/m) and joint damping.
        home_arm: Each arm's joints 1 to 6 at home.
        grip: The left gripper's lowest target (m), an aid to its exploration: it never closes fully.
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
    for actuator in list(scene_spec.actuators):  # replaced by joint position actuators
        scene_spec.delete(actuator)
    for side in ("left", "right"):
        for body in scene_spec.bodies:
            if body.name.startswith(f"{side}/"):
                body.gravcomp = 1.0
                for geom in body.geoms:  # only the gripper collides
                    geom.contype = 0
                    geom.conaffinity = int(body.name[-1] in "678")
        for i, (kp, damping) in enumerate(gains, 1):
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
        for link in (7, 8):  # each finger's contact flag against the table
            scene_spec.body(f"{side}/fr_link{link}").first_geom().name = f"{side}/finger{link}"
            mjcf_scene.build_contact_sensor(
                scene_spec,
                f"table_contact_{side}/finger{link}_found",
                (mujoco.mjtObj.mjOBJ_GEOM, "table"),
                (mujoco.mjtObj.mjOBJ_GEOM, f"{side}/finger{link}"),
                reduce="mindist",
            )
    # a 4 x 3 x 6 cm box on the table
    box_home = (-0.16, 0.0, 0.03, 1.0, 0.0, 0.0, 0.0)
    box = scene_spec.worldbody.add_body(name="box", pos=box_home[:3])
    box.add_freejoint(name="box")
    box.add_geom(
        name="box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.02, 0.015, 0.03],
        mass=0.044,
        rgba=[1.0, 0.0, 0.0, 1.0],
        friction=[1.0, 0.05, 0.001],
        condim=4,
        solref=[0.01, 1.0],
    )
    box.add_site(name="box_top", pos=[0.0, 0.0, 0.02])
    box.add_site(name="box_bottom", pos=[0.0, 0.0, -0.02])
    # the initial state: the arms at home with their fingers open (m), each actuator holding its joint's angle
    arm_home = [*home_arm, 0.037, 0.037]
    arm_ctrl = [*home_arm, 0.037]
    scene_spec.add_key(name="home", qpos=[*arm_home, *arm_home, *box_home], ctrl=[*arm_ctrl, *arm_ctrl])
    gripper = scene_spec.actuator("left/joint7")
    gripper.ctrlrange = [grip, gripper.ctrlrange[1]]
    return Scene(
        physics.apply(scene_spec), torch_stream=True, key="home", njmax=128, nconmax=32
    )  # entities "left", "right" and "box" (sites `_top`, `_bottom`); contacts "table_contact"


class Box(Component):
    """The box at rest near home (+-`spread` m in x, y), its target within 15 cm of (0.2, 0, 0.25), x >= 0.15."""

    def __init__(self, env: Env, spread: Tuple[float, float] = (0.05, 0.1)):
        self.left, self.right, self.box = env.sim.entity("left"), env.sim.entity("right"), env.sim.entity("box")
        self.gripper = self.left.find_sites(["gripper"])[0]
        """The gripper site's index, the same on both arms (they are alike)."""
        self.wrist = self.left.find_bodies(["fr_link6"])[0]
        """The gripper site's body, whose frame is the site's."""
        self.fingers = [self.left.joint_names.index(f"fr_joint{i}") for i in (7, 8)]
        self.sites = self.box.find_sites(["_top", "_bottom"])
        self.width = float(env.sim.mjm.geom("box").size[1])
        """The box's half width (m)."""
        self.spread = torch.tensor(spread, device=env.device)
        self.home = self.box.data.default_root_state[:7]
        self.center = torch.tensor([0.2, 0.0, 0.25], device=env.device)
        self.target = torch.zeros(env.num_envs, 3, device=env.device)

    @torch.compile
    def place(self, env: Env, mask: torch.Tensor):
        """Place the box and draw its target in the worlds `mask` marks."""
        box, n, device = self.box, env.num_envs, env.device
        offset = self.spread * (2 * torch.rand(n, 2, device=device) - 1)
        box.write_root_link_pose_to_sim(torch.cat([self.home[:2] + offset, self.home[2:].expand(n, 5)], 1), mask)
        box.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=device), mask)
        target = self.center + 0.15 * (2 * torch.rand(n, 3, device=device) - 1)
        target[:, 0].clamp_(min=0.15)
        self.target.copy_(torch.where(mask[:, None], target, self.target))  # in place: CUDA graphs may replay it

    @torch.compile
    def state(self, env: Env) -> torch.Tensor:
        """The state, finger openings past the box's width, sites, frames, the box from its target, the progress."""
        data, left, right, box = env.sim.data.torch, self.left.data, self.right.data, self.box.data
        gripper, wrist, fingers, (top, bottom) = self.gripper, self.wrist, self.fingers, self.sites
        values = [
            data.qpos,  # both arms' joints, then the box's free joint
            data.qvel,
            left.joint_pos[:, fingers] - self.width,
            right.joint_pos[:, fingers] - self.width,
            box.site_pos_w[:, top],
            box.site_pos_w[:, bottom],
            left.site_pos_w[:, gripper],
            left.body_link_mat_w[:, wrist, 1:].flatten(1),  # the frames' rows 2 and 3
            right.site_pos_w[:, gripper],
            right.body_link_mat_w[:, wrist, 1:].flatten(1),
            box.body_link_mat_w[:, 0, 1:].flatten(1),
            box.root_link_pos_w - self.target,
            env.steps[:, None] / env.config.terminations["timeout"].params["steps"],  # the progress
        ]
        return torch.cat(values, 1)

    def at_target(self, env: Env) -> torch.Tensor:
        """The box within 5 cm of its target."""
        return (self.target - self.box.data.root_link_pos_w).norm(dim=1) < 0.05


class Handover(Component):
    """The reward: the potential's rise (the rewards' weighted mean) over its best; a handover bonus; -0.1 per drop.

    Args:
        weights: Each reward's weight in the potential.
        handover: The handover point (m).
    """

    def __init__(
        self,
        env: Env,
        box: Box,
        weights: Mapping[PotentialCost, float] = POTENTIAL,
        handover: Tuple[float, float, float] = (0.0, 0.0, 0.24),
    ):
        self.box, self.weights, self.handover = box, dict(weights), torch.tensor(handover, device=env.device)
        self.table = env.sim.contact("table_contact")
        """The fingers' contacts with the table."""
        n, device = env.num_envs, env.device
        self.reward, self.best = torch.zeros(n, device=device), torch.zeros(n, device=device)
        self.picked = torch.zeros(n, dtype=torch.bool, device=device)
        self.dropped = torch.zeros(n, dtype=torch.bool, device=device)
        self.rewards = {name: torch.zeros(n, device=device) for name in POTENTIAL}

    def total(self, env: Env) -> torch.Tensor:
        """The step's reward."""
        return self.reward

    def term(self, env: Env, name: PotentialCost) -> torch.Tensor:
        """The step's reward `name` of the potential."""
        return self.rewards[name]

    def is_dropped(self, env: Env) -> torch.Tensor:
        """The box dropped after its lift."""
        return self.dropped

    @torch.compile
    def step(self, env: Env):
        """Score the step: the rewards, the potential and the reward, the box's lift and drop."""
        left, right, box = self.box.left.data, self.box.right.data, self.box.box.data
        box_pos, (top, bottom), gripper = box.root_link_pos_w, self.box.sites, self.box.gripper
        left_gripper, right_gripper = left.site_pos_w[:, gripper], right.site_pos_w[:, gripper]
        before = (box_pos[:, 0] < -0.1).float()  # the box left of the handover point
        past = (box_pos[:, 0] >= 0.0).float()  # the box right of it
        between = (1 - before) * (1 - past)
        left_grasp = torch.exp(-10 * (box.site_pos_w[:, top] - left_gripper).norm(dim=-1)) * (before + between)
        right_near = torch.exp(-10 * (box.site_pos_w[:, bottom] - right_gripper).norm(dim=-1))
        right_grasp = right_near * (between + 2 * past)  # biased past the handover point
        box_at_handover = torch.exp(-10 * (box_pos - self.handover).norm(dim=-1))
        left_at_handover = torch.exp(-10 * (left_gripper - self.handover).norm(dim=-1))
        box_at_target = torch.exp(-10 * (self.box.target - box_pos).norm(dim=-1))
        left_withdrawn = torch.sigmoid(-100 * left_gripper[:, 0])  # a logistic step: the left gripper left of x 0
        box_across = torch.sigmoid(100 * (box_pos[:, 0] - 0.1))  # the box right of x 0.1 m
        rewards = {
            "gripper_box": left_grasp + right_grasp,
            "box_handover": torch.maximum(box_at_handover, left_at_handover * past),
            "handover_target": box_at_target * right_grasp * left_withdrawn,
            "no_table_collision": 1 - (self.table.data.found > 0).any(1).float(),
        }
        for name, value in rewards.items():  # in place, as all state: CUDA graphs may replay the step
            self.rewards[name].copy_(value)
        weighted = [torch.nan_to_num(self.rewards[name]) * w for name, w in self.weights.items()]
        potential = torch.stack(weighted).sum(0) / sum(self.weights.values())
        bonus = 0.02 * potential * left_withdrawn * box_across
        rise = (potential - self.best).clamp(min=0.0)
        self.best.copy_(torch.maximum(potential, self.best))
        self.picked |= box_pos[:, 2] > 0.15  # m
        self.dropped.copy_(self.picked & (box_pos[:, 2] < 0.05))  # penalized, and ends the episode
        first = env.steps == 1  # no rise from the reset's zero best
        self.reward.copy_(torch.where(first, 0.0, rise + bonus) - 0.1 * self.dropped.float())

    def reset(self, mask: torch.Tensor):
        self.best.masked_fill_(mask, 0.0)
        self.picked &= ~mask


class FirstHandover(mdp.FirstEpisode):
    """`mdp.FirstEpisode`, a success: the box at its target."""

    def __init__(self, env: Env, box: Box):
        super().__init__(env, success=box.at_target)


ALOHA_HANDOVER = EnvConfig(
    num_envs=2048,
    dt=0.02,
    scene=build_scene,
    devices={"arms": SimDriver},  # the left arm's joints, then the right's
    actions=Action(mdp.DeltaTarget.targets, device="arms"),
    observations={"policy": [Observation(Box.state)], "critic": [Observation(Box.state)]},
    components={
        "action": Use(mdp.DeltaTarget, scale=0.015),  # rad (m) per step
        "handover": Handover,
        "box": Box,
        "first_episode": FirstHandover,
    },
    rewards={
        "handover": Reward(Handover.total, weight=50.0),  # per step: 1 / dt
        **{name: Reward(Handover.term, weight=0.0, name=name) for name in POTENTIAL},  # to log
    },
    terminations={
        "diverged": Termination(mdp.diverged),
        "off_table": Termination(mdp.out_of_bounds, keys="box"),
        "dropped": Termination(Handover.is_dropped),
        "timeout": Termination(mdp.time_out, time_out=True, steps=250),
    },
    resets={  # the arms at home, at rest, their targets there
        "left": Reset(mdp.reset_joints, entity="left", ctrl=True),
        "right": Reset(mdp.reset_joints, entity="right", ctrl=True),
        "box": Reset(Box.place),
    },
    events={"first_episode": Event(FirstHandover.record)},
)


__all__ = ["ALOHA_HANDOVER", "PHYSICS", "build_scene"]
