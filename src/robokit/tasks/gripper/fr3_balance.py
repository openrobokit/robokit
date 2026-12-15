"""FR3 balance: a Franka FR3 tilts a plate on its flange to roll a ball after a drifting goal; `FR3_BALANCE`."""

from pathlib import Path

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.costs import SensorCost, StateCost
from robokit.env import Action, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import SimDriver


LIMITS = np.array([2.62] * 4 + [5.26, 4.18, 5.26])  # joint speed limits, rad/s
REST = 0.04415  # the ball's resting height on the plate
# start (seed 11): the arm holds the plate level with the ball resting on it
QPOS0 = [1.37404, -1.40987, -0.97431, -2.5512, 2.16327, 1.74726, 2.01986, 0.30211, 0.02328, 0.74355, -0.47285, 0, 0, -0.88115]  # fmt: skip
# the goal each 10 ms step: a point on the plate drifting on a slow sine around (0.05, 0.04), from phase 11.458 s
GOAL = np.c_[[0.05, 0.04] + 0.04 * np.sin(2 * np.pi * 0.06 * (11.458 + np.arange(2000) * 0.01))[:, None], [REST] * 2000]


def build_spec() -> mujoco.MjSpec:
    """The FR3 on joint-velocity servos with a plate on its flange; a ball on the plate."""
    from robot_descriptions import fr3_mj_description

    scene = mujoco.MjSpec.from_file(fr3_mj_description.MJCF_PATH)
    scene.meshdir = str(Path(fr3_mj_description.MJCF_PATH).parent / scene.meshdir)  # absolute, for the viewer's copy
    scene.delete(scene.key("home"))
    for geom in [g for g in scene.geoms if g.group == 3]:  # arm collision meshes: only the plate touches the ball
        scene.delete(geom)
    for actuator, limit in zip(scene.actuators, LIMITS):
        actuator.gainprm[0], actuator.biasprm[:3] = 50.0, [0.0, 0.0, -50.0]
        actuator.inheritrange, actuator.ctrlrange = 0.0, [-limit, limit]
        actuator.forcelimited, actuator.forcerange = True, scene.joint(actuator.target).actfrcrange
    mount = scene.body("fr3_link7").add_body(name="mount", pos=[0, 0, 0.107])
    mount.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.018, 0.025, 0], pos=[0, 0, 0.025], mass=0.125, contype=0,
        conaffinity=0, rgba=[0.1, 0.1, 0.1, 1],
    )  # fmt: skip
    mount.add_body(name="plate", pos=[0, 0, 0.05025], quat=[0.930418, 0, 0, -0.366501]).add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.195, 0.25, 0.00425], mass=1.0, friction=[0.3, 0.005, 0.002],
        solimp=[0.0, 0.95, 0.005, 0.5, 2.0], rgba=[0.6, 0.6, 0.65, 1],
    )  # fmt: skip
    for body in scene.bodies[1:]:  # the arm's controller cancels gravity
        body.gravcomp = 1.0
    ball = scene.worldbody.add_body(name="ball")
    ball.add_freejoint(name="ball")
    ball.add_geom(
        size=[0.04, 0, 0], mass=0.1, friction=[0.06, 0.001, 0.002], condim=6, solimp=[0.9, 0.99, 0.001, 0.5, 2],
        rgba=[0.9, 0.5, 0.1, 1],
    )  # fmt: skip  # condim 6: the ball rolls, against rolling friction
    scene.add_sensor(
        name="ball_on_plate", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_BODY, objname="ball",
        reftype=mujoco.mjtObj.mjOBJ_BODY, refname="plate",
    )  # fmt: skip
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = 0.01, 16, 20
    scene.option.cone, scene.option.jacobian = mujoco.mjtCone.mjCONE_ELLIPTIC, mujoco.mjtJacobian.mjJAC_DENSE
    return scene


def build_scene() -> Scene:
    """The arm and ball at `QPOS0`."""
    return Scene(build_spec().compile(), data={"qpos": QPOS0}, nconmax=3, njmax=39)


# each plan's goal (and the arm's pose) held at its start step
COSTS = {
    "ball": SensorCost(GOAL, {"ball_on_plate": 30.0}, freeze_reference=True),
    "pose": StateCost(np.array([QPOS0]), np.zeros((1, 13)), np.r_[[15] * 7, [0] * 6], freeze_reference=True),
}
"""The ball's squared distance to the goal; the arm's to its level-plate pose, 15 per rad (the ball's speeds free)."""


FR3_BALANCE = EnvConfig(
    num_envs=1,
    dt=0.01,
    scene=build_scene,
    devices={"arm": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="arm"),
    observations={"policy": [Observation(mdp.measurement, device="arm")]},
    components={
        "action": Use(mdp.ReferenceTarget, bounds=0.6 * np.c_[-LIMITS, LIMITS]),  # about zero joint velocities
        "ball": Use(mdp.CostReward, term=COSTS["ball"], terminal=701.0),
        "pose": Use(mdp.CostReward, term=COSTS["pose"]),
    },
    rewards={  # the ball to the goal, the arm near its level-plate pose
        "ball": Reward(mdp.CostReward.cost, weight=-1.0),
        "pose": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
