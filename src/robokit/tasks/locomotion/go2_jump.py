"""Go2 jump: a torque-driven Unitree Go2 makes four 40 cm jumps onto 10 cm foot circles; `GO2_JUMP` is its config."""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit import mdp
from robokit.costs import ContactCost, SensorCost
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reward, Scene, Use
from robokit.sim import SimDriver


FEET = ("FR", "FL", "RR", "RL")


@dataclass(frozen=True)
class Jumps:
    """The episode, a jump each second, and the legs' floor shapes; stage `j` follows the `j`-th landing."""

    steps: int = 400  # 8 s
    stage: int = 50  # steps a jump, of 20 ms
    dt: float = 0.02
    horizon: int = 64  # reference steps past the episode, where the plans' horizon runs
    foot_radius: float = 0.033  # holds the foot mesh, with room for the soft contact's 1 cm sink
    capsules: Tuple[Tuple[str, Tuple[float, ...], float], ...] = (  # (link, fromto, radius), fit to its mesh
        ("thigh", (-0.01, 0, -0.05, -0.0025, 0, -0.2), 0.03),
        ("calf", (0, 0, 0.01, 0.001, 0, -0.195), 0.02),
    )

    @property
    def stages(self) -> np.ndarray:
        """Each reference step's stage: the jumps landed so far."""
        return np.minimum(np.arange(self.steps + self.horizon) // self.stage, 4)

    @property
    def torso(self) -> np.ndarray:
        """Each stage's torso target `(5, 3)`, 40 cm further."""
        return np.c_[0.4 * np.arange(5), np.zeros(5), np.full(5, 0.27)]

    @property
    def circles(self) -> np.ndarray:
        """Each stage's four foot circle centers `(5, 4, 3)`, in `FEET` order."""
        feet = [[0.2, -0.135, -0.27], [0.2, 0.135, -0.27], [-0.2, -0.135, -0.27], [-0.2, 0.135, -0.27]]
        return self.torso[:, None] + np.array(feet)


JUMPS = Jumps()


def build_spec() -> mujoco.MjSpec:
    """Menagerie's Go2 with a heavier base, light joint damping, PD servos and only the legs meeting the floor."""
    from robot_descriptions import go2_mj_description

    scene = mujoco.MjSpec.from_file(str(Path(go2_mj_description.MJCF_PATH).parent / "scene_mjx.xml"))
    scene.meshdir = str(Path(go2_mj_description.MJCF_PATH).parent / "assets")  # absolute, for the viewer's copy
    scene.option.timestep, scene.option.iterations, scene.option.impratio = JUMPS.dt, 2, 1.0
    scene.body("base").mass = 7.921
    for joint in scene.joints[1:]:  # the leg joints
        joint.damping[0] = 0.65
    for geom in scene.geoms:
        if geom.group == 3:  # collision shapes: contype 0 touches only the floor, conaffinity 0 not even that
            geom.contype, geom.conaffinity = 0, int(geom.name in FEET)
        if geom.name in FEET:
            geom.priority, geom.condim, geom.size[0] = 0, 3, JUMPS.foot_radius
    for leg in FEET:
        for link, fromto, radius in JUMPS.capsules:
            scene.body(f"{leg}_{link}").add_geom(
                type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=fromto, size=[radius, 0, 0], group=3, contype=0, conaffinity=1,
            )  # fmt: skip
    # PD servos (kp 30, no torque limit) on the joints, their targets clipped to the jump's joint ranges
    ranges = {"hip": [-0.5, 0.5], "thigh": [0.4, 2.0], "calf": [-2.3, -1.3]}
    for actuator in scene.actuators:
        lo_hi = [0.4, 1.4] if actuator.name in ("RR_thigh", "RL_thigh") else ranges[actuator.name[3:]]
        actuator.gainprm[0], actuator.biasprm[:3], actuator.ctrlrange = 30.0, [0.0, -30.0, 0.0], lo_hi
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for leg in ("RL", "RR"):
        scene.joint(f"{leg}_thigh_joint").range = [-0.5236, 4.5379]
    site, body = mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_XBODY
    for foot in FEET:
        scene.add_sensor(name=foot, type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=site, objname=f"{foot}_foot")
    scene.add_sensor(name="torso_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS, objtype=body, objname="base")
    scene.add_sensor(name="torso_zaxis", type=mujoco.mjtSensor.mjSENS_FRAMEZAXIS, objtype=body, objname="base")
    scene.add_sensor(  # the world x axis seen from the torso: its heading is minus the torso's yaw
        name="heading", type=mujoco.mjtSensor.mjSENS_FRAMEXAXIS, objtype=body, objname="world", reftype=body,
        refname="base",
    )  # fmt: skip
    return scene


def build_scene() -> Scene:
    """The Go2 standing (27 cm)."""
    return Scene(build_spec().compile(), key="home", nconmax=120, njmax=500)


class Targets(Component):
    """The torso's and feet's targets per stage, the PD targets' mid-range reference, and the costs of missing them."""

    def __init__(self, env: Env):
        model, stages = env.sim.mjm, JUMPS.stages
        adr = {model.sensor(i).name: model.sensor_adr[i] for i in range(model.nsensor)}
        sensor_ref = np.zeros((JUMPS.steps + JUMPS.horizon, model.nsensordata))
        sensor_ref[:, adr["torso_pos"] : adr["torso_pos"] + 3] = JUMPS.torso[stages]
        sensor_ref[:, adr["torso_zaxis"] + 2] = sensor_ref[:, adr["heading"]] = 1.0  # upright, heading 0
        for i, foot in enumerate(FEET):
            sensor_ref[:, adr[foot] : adr[foot] + 3] = JUMPS.circles[stages, i]
        self.ctrl_ref = model.actuator_ctrlrange.mean(1)[None]
        """The PD targets' reference `(1, 12)`, mid-range (`mdp.ReferenceTarget`)."""
        weight = {"torso_pos": 1.0, "torso_zaxis": 1.0, **{f: [10.0, 10.0, 0.0] for f in FEET}}
        self.track = SensorCost(sensor_ref, weight)
        """The cost of the torso and feet off the stage's targets (`mdp.CostReward`)."""
        self.heading = SensorCost(sensor_ref, {"heading": 0.3}, residual="heading")
        """The cost of the heading off 0 (`mdp.CostReward`)."""


# pull the feet over the stage's circles, reward feet down inside them, penalize touches outside every circle
LANDINGS = ContactCost(
    FEET, JUMPS.circles[JUMPS.stages], np.full((JUMPS.steps + JUMPS.horizon, 4), 0.1),
    np.c_[JUMPS.circles[..., :2].reshape(-1, 2), np.full(20, 0.1)].reshape(5, 4, 3).transpose(1, 0, 2)[None],
    weight=0.1, penalty=0.1, margin=0.001,
)  # fmt: skip
"""The cost of landings off the stage's foot circles (`mdp.CostReward`)."""


GO2_JUMP = EnvConfig(
    num_envs=1,
    dt=JUMPS.dt,
    scene=build_scene,
    devices={"robot": SimDriver},
    actions=Action(mdp.ReferenceTarget.targets, device="robot"),  # PD targets: offsets from mid-range
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={  # the targets, then each reward's `CostReward`, named like it
        "targets": Targets,
        "action": Use(mdp.ReferenceTarget, ref="targets.ctrl_ref"),
        "track": Use(mdp.CostReward, term="targets.track"),
        "heading": Use(mdp.CostReward, term="targets.heading"),
        "feet": Use(mdp.CostReward, term=LANDINGS),
    },
    rewards={  # pull the torso and feet over the stage's targets, at heading 0, and land the feet in the circles
        "track": Reward(mdp.CostReward.cost, weight=-1.0),
        "heading": Reward(mdp.CostReward.cost, weight=-1.0),
        "feet": Reward(mdp.CostReward.cost, weight=-1.0),
    },
)
