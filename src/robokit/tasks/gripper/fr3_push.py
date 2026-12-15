"""FR3 push: a Franka FR3 with a pusher stick pushes a T block to a goal 15 cm away, turned 45 deg; `FR3_PUSH`."""

import functools
from pathlib import Path

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.costs import AlignCost, SensorCost, StateCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.helpers.sim_mpc import CartesianControl
from robokit.sim import Sim, SimDriver
from robokit.xform.numpy import quaternion_apply


# start: the arm holds the pusher tip 3.9 cm up at (0.696, -0.081); the block rests at (0.539, -0.064), turned 33 deg
QPOS0 = [0.21119, 0.86587, -0.39529, -1.54592, 0.41525, 2.32759, -1.91761, 0.5389, -0.0638, 0.031, 0.95804, 0, 0, 0.28662]  # fmt: skip
GOAL = [0.5, 0.08, 0.031, 0.99480, 0, 0, -0.10182]  # the block 14.9 cm away, turned 45 deg back (to -12 deg)
BARS = [([0.05, 0.025, 0.025], 0.0, 0.087), ([0.025, 0.08, 0.025], 0.075, 0.123)]  # half sizes, x, mass


def build_spec() -> mujoco.MjSpec:
    """The FR3 on joint-velocity servos with a pusher on its flange; a T block on a table."""
    from robot_descriptions import fr3_mj_description

    scene = mujoco.MjSpec.from_file(fr3_mj_description.MJCF_PATH)
    scene.meshdir = str(Path(fr3_mj_description.MJCF_PATH).parent / scene.meshdir)  # absolute, for the viewer's copy
    scene.delete(scene.key("home"))
    for geom in [g for g in scene.geoms if g.group == 3]:  # arm collision meshes: only the pusher touches the block
        scene.delete(geom)
    for actuator, limit in zip(scene.actuators, [2.62] * 4 + [5.26, 4.18, 5.26]):  # rad/s
        actuator.gainprm[0], actuator.biasprm[:3] = 50.0, [0.0, 0.0, -50.0]
        actuator.inheritrange, actuator.ctrlrange = 0.0, [-limit, limit]
        actuator.forcelimited, actuator.forcerange = True, scene.joint(actuator.target).actfrcrange
    pusher = scene.body("fr3_link7").add_body(name="pusher", pos=[0, 0, 0.107])
    pusher.add_geom(
        name="stick", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 0.01, 0.0625], pos=[0, 0, 0.0625], conaffinity=0
    )
    pusher.add_body(name="tip", pos=[0, 0, 0.125]).add_geom(
        size=[0.015, 0, 0], friction=[0.01, 0.005, 1e-4], solref=[0.03, 1.1], solimp=[0.5, 0.95, 0.002, 0.5, 2],
        conaffinity=0,
    )  # fmt: skip
    for body in scene.bodies[1:]:  # the arm's controller cancels gravity
        body.gravcomp = 1.0
    soft = {"solref": [0.03, 1.0], "solimp": [0.5, 0.95, 0.002, 0.5, 2]}
    scene.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.35, 0.45, 0.0075], pos=[0.5, 0, -0.0015], friction=[0.6, 0.005, 1e-4],
        rgba=[0.65, 0.65, 0.65, 1], contype=2, conaffinity=0, **soft,
    )  # fmt: skip
    block = scene.worldbody.add_body(name="block")
    block.add_freejoint(name="block")
    for size, x, mass in BARS:
        block.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=[x, 0, 0], mass=mass, friction=[0.1, 0.001, 0.01],
            rgba=[0.9, 0.5, 0.1, 1], contype=0, conaffinity=3, **soft,
        )  # fmt: skip  # the block touches the pusher (bit 1) and the table (bit 2)
    frame = {"type": mujoco.mjtSensor.mjSENS_FRAMEPOS, "objtype": mujoco.mjtObj.mjOBJ_BODY}
    for i, xy in enumerate([(-0.03, 0), (0.075, 0.05), (0.075, -0.05)]):  # points on the block that draw the tip
        block.add_site(name=f"side_{i}", pos=[*xy, 0])
        scene.add_sensor(name=f"tip_to_side_{i}", objname="tip", reftype=mujoco.mjtObj.mjOBJ_SITE, refname=f"side_{i}", **frame)  # fmt: skip
    scene.add_sensor(name="block", objname="block", **frame)  # a body's frame sensors read its center of mass
    scene.add_sensor(name="tip", objname="tip", **frame)
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = 0.01, 10, 16
    scene.option.cone, scene.option.jacobian = mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE
    return scene


def build_scene() -> Scene:
    """The arm and block at `QPOS0`."""
    return Scene(build_spec().compile(), data={"qpos": QPOS0}, nconmax=42, njmax=147)


class Costs(Component):
    """The costs on the block's pose and the tip's place behind it, on the scene's model."""

    def __init__(self, env: Env):
        model = env.sim.mjm
        com = np.asarray(GOAL[:3]) + quaternion_apply(np.asarray(GOAL[3:]), model.body("block").ipos)
        self.goal_com = com
        """The block's center of mass at the goal `(3,)`."""
        sensor_ref = np.zeros((1, model.nsensordata))
        sensor_ref[:, model.sensor("block").adr[0] : model.sensor("block").adr[0] + 3] = com
        qpos_ref, qvel_ref = np.array([QPOS0[:7] + GOAL]), np.zeros((1, model.nv))
        self.block = SensorCost(sensor_ref, {"block": 50.0}, norm=True)  # its center to the goal's, 50 per m
        self.angle = StateCost(qpos_ref, qvel_ref, np.r_[[0] * 10, 5, 5, 5])  # and its angle, 5 per rad
        self.tip = SensorCost(sensor_ref, {f"tip_to_side_{i}": 0.05 for i in range(3)}, norm=True)  # near the block
        self.behind = AlignCost("block", "tip", com[None], weight=0.9)  # behind it as seen from the goal


@functools.cache
def _pusher(model: mujoco.MjModel) -> CartesianControl:
    """The pusher's `CartesianControl` on `model`, built once per model."""
    return CartesianControl(
        model, "tip", position_ref=[0, 0, 0.039], q_wxyz_ref=[0, 0.7071, 0.7071, 0], position_gain=[0, 0, 1],
        rotation_gain=[1, 1, 1],
    )  # fmt: skip


def _pusher_control(sim: Sim):
    """The pusher's planar velocity commands to joint velocities that hold it upright 3.9 cm up."""
    _pusher(sim.mjm)(sim)


FR3_PUSH = EnvConfig(
    num_envs=1,
    dt=0.01,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="arm"),
    observations={"policy": [Observation(mdp.measurement, device="arm")]},
    components={
        "action": Use(  # the pusher's x, y velocity in m/s about zero commands; the other commands unused
            mdp.ReferenceTarget, bounds=[[-0.25, 0.25]] * 2 + [[0.0, 0.0]] * 5, control=_pusher_control
        ),
        "costs": Costs,
        "block": Use(mdp.CostReward, term="costs.block", terminal=501.0),
        "angle": Use(mdp.CostReward, term="costs.angle", terminal=501.0),
        "tip": Use(mdp.CostReward, term="costs.tip"),
        "behind": Use(mdp.CostReward, term="costs.behind"),
    },
    rewards={  # push the block to the goal's pose, the tip near it and behind it
        "block": Reward(mdp.CostReward.cost, weight=-1.0),
        "angle": Reward(mdp.CostReward.cost, weight=-1.0),
        "tip": Reward(mdp.CostReward.cost, weight=-1.0),
        "behind": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
