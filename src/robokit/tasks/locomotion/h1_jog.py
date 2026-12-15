"""H1 jog: a torque-driven Unitree H1 ramps its forward speed to 2 m/s over 3 s; `H1_JOG` is its config."""

from pathlib import Path

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.costs import SensorCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import SimDriver


STEPS, DT, SPEED = 400, 0.02, 2.0  # an 8 s episode
T = STEPS + 64  # reference steps: the horizon runs past the episode


def build_spec() -> mujoco.MjSpec:
    """Menagerie's H1 on PD servos within the jog's ranges, touching the floor with one capsule per foot."""
    from robot_descriptions import h1_mj_description

    scene = mujoco.MjSpec.from_file(str(Path(h1_mj_description.MJCF_PATH).parent / "scene.xml"))
    scene.meshdir = str(Path(h1_mj_description.MJCF_PATH).parent / "assets")  # absolute, for the viewer's copy
    scene.option.timestep, scene.option.iterations, scene.option.ls_iterations = DT, 2, 5
    scene.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    for geom in scene.geoms:
        if geom.group == 3:  # body collision shapes
            geom.contype = geom.conaffinity = 0
    for side in ("left", "right"):
        scene.body(f"{side}_ankle_link").add_geom(
            name=f"{side}_foot", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.014, 0, 0], group=3, conaffinity=0,
            fromto=[0.115, 0, -0.056, -0.035, 0, -0.056], density=0,
        )  # fmt: skip
    # PD targets clip to the jog's ranges
    leg, arm = [[-0.3, 0.3], [-0.3, 0.3], [-1.0, 1.0], [0.0, 1.74], [-0.6, 0.4]], [[-0.78, 0.78]] + [[-0.3, 0.3]] * 3
    # PD servos with kp 200 (60 on the ankles and arms) and kd = kp / 40, their torques clipped to the motor limits
    for actuator, lo_hi in zip(scene.actuators, leg * 2 + [[-0.5, 0.5]] + arm * 2):
        kp = 60.0 if any(n in actuator.name for n in ("ankle", "shoulder", "elbow")) else 200.0
        actuator.forcerange, actuator.forcelimited = actuator.ctrlrange, mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.gainprm[0], actuator.biasprm[:3], actuator.ctrlrange = kp, [0.0, -kp, -kp / 40], lo_hi
        actuator.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    scene.body("torso_link").add_site(name="torso")
    sensor, site = mujoco.mjtSensor, mujoco.mjtObj.mjOBJ_SITE
    body, geom = mujoco.mjtObj.mjOBJ_XBODY, mujoco.mjtObj.mjOBJ_GEOM
    scene.add_sensor(name="torso_vel", type=sensor.mjSENS_VELOCIMETER, objtype=site, objname="torso")
    scene.add_sensor(name="torso_gyro", type=sensor.mjSENS_GYRO, objtype=site, objname="torso")
    scene.add_sensor(name="torso_pos", type=sensor.mjSENS_FRAMEPOS, objtype=site, objname="torso")
    scene.add_sensor(name="pelvis_zaxis", type=sensor.mjSENS_FRAMEZAXIS, objtype=body, objname="pelvis")
    scene.add_sensor(  # the world x axis seen from the torso: its heading is minus the torso's yaw
        name="heading", type=sensor.mjSENS_FRAMEXAXIS, objtype=body, objname="world", reftype=site, refname="torso"
    )
    for side in ("left", "right"):  # foot height: the capsule's distance to the floor
        scene.add_sensor(name=f"{side}_foot", type=sensor.mjSENS_GEOMDIST, objtype=geom, objname=f"{side}_foot",
                         reftype=geom, refname="floor", cutoff=10.0)  # fmt: skip
    for actuator in scene.actuators:
        scene.add_sensor(name=f"frc_{actuator.name}", type=sensor.mjSENS_ACTUATORFRC, objtype=mujoco.mjtObj.mjOBJ_ACTUATOR,
                         objname=actuator.name)  # fmt: skip
    return scene


def build_scene() -> Scene:
    """The H1 standing, knees bent."""
    return Scene(build_spec().compile(), key="home", nconmax=120, njmax=500)


class Targets(Component):
    """The jog's sensor targets, the PD targets' mid-range reference, and the costs of missing them."""

    def __init__(self, env: Env):
        model = env.sim.mjm
        # forward speed ramping to 2 m/s, the torso at 1.3 m, upright, heading 0
        t = np.arange(T) * DT
        velocity = np.minimum(SPEED * t / 3.0, SPEED)
        # alternating 20 cm foot lifts at 2 Hz (each foot down 30% of a cycle)
        angle = (t[:, None] * 4 * np.pi + 2 * np.pi - 2 * np.pi * np.array([0.0, 0.5])) % (2 * np.pi) - np.pi
        lift = 0.2 * np.abs(np.cos(np.clip(angle * 0.5 / 0.7, -np.pi / 2, np.pi / 2)))  # (T, left/right)
        adr = {model.sensor(i).name: model.sensor_adr[i] for i in range(model.nsensor)}
        sensor_ref = np.zeros((T, model.nsensordata))
        sensor_ref[:, adr["torso_vel"]], sensor_ref[:, adr["torso_pos"] + 2] = velocity, 1.3
        sensor_ref[:, adr["pelvis_zaxis"] + 2] = sensor_ref[:, adr["heading"]] = 1.0
        sensor_ref[:, adr["left_foot"]], sensor_ref[:, adr["right_foot"]] = lift.T
        self.sensor_ref = sensor_ref
        """The sensors' targets `(T, nsensordata)`."""
        weight = {
            "torso_vel": [1.0, 1.0, 0.0], "torso_gyro": [0.0, 0.0, (np.pi / 180) ** 2], "torso_pos": [0.0, 0.0, 0.5],
            "pelvis_zaxis": 0.5, "left_foot": 5.0, "right_foot": 5.0,
        }  # fmt: skip
        # small torques
        for i in range(model.nu):
            weight[f"frc_{model.actuator(i).name}"] = 0.01 / model.actuator_forcerange[i, 1] ** 2
        self.ctrl_ref = model.actuator_ctrlrange.mean(1)[None]
        """The PD targets' reference `(1, 19)`, mid-range (`mdp.ReferenceTarget`)."""
        self.track = SensorCost(sensor_ref, weight)
        """The cost of speed, height, uprightness and foot lifts off their targets, and torques (`mdp.CostReward`)."""
        self.heading = SensorCost(sensor_ref, {"heading": 0.1}, residual="heading")
        """The cost of the heading off 0 (`mdp.CostReward`)."""


H1_JOG = EnvConfig(
    num_envs=1,
    dt=DT,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="robot"),  # PD targets: offsets from mid-range
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={  # the targets, then each reward's `CostReward`, named like it
        "targets": Targets,
        "action": Use(mdp.ReferenceTarget, ref="targets.ctrl_ref"),
        "track": Use(mdp.CostReward, term="targets.track"),
        "heading": Use(mdp.CostReward, term="targets.heading"),
    },
    rewards={  # track speed, height, uprightness, foot lifts and heading with small torques
        "track": Reward(mdp.CostReward.cost, weight=-1.0),
        "heading": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
