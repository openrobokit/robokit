"""Traverse a series of uneven platforms with a torso-mounted G1 depth camera."""

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Env, EnvConfig, Observation, Reset, Scene, Termination
from robokit.sim import RenderConfig, Sim, SimDriver, mjcf_scene
from robokit.tasks.locomotion.g1_velocity import build_robot


def build_scene() -> Scene:
    """Build stepping platforms from boxes and reuse the articulated Unitree G1 (entity "robot")."""
    robot, home = build_robot(depth=True)
    for key in list(robot.keys):
        robot.delete(key)
    robot.worldbody.first_body().pos = (0, 0, 0)
    for actuator in robot.actuators:
        name = actuator.name
        if "_ankle_" in name:
            actuator.forcerange = (-50.0, 50.0)
        elif name.endswith(("wrist_pitch_joint", "wrist_yaw_joint")):
            actuator.forcerange = (-5.0, 5.0)
    start = (3.25, 2.15, 1.340, 0, 0, 0, 1)
    spec = mjcf_scene.build_scene_spec([(robot, start)], timestep=0.0025)
    for index, (x, y, length, width, height) in enumerate(
        (
            (3.30, 2.15, 0.90, 1.20, 0.54),
            (2.38, 2.10, 0.90, 1.15, 0.44),
            (1.50, 2.05, 0.82, 1.15, 0.40),
            (0.68, 2.25, 0.78, 1.10, 0.47),
            (-0.19, 2.35, 0.92, 1.25, 0.37),
            (-1.18, 2.30, 1.00, 1.24, 0.42),
        )
    ):
        spec.worldbody.add_geom(
            name=f"platform_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(x, y, height / 2),
            size=(length / 2, width / 2, height / 2),
            rgba=(0.83, 0.85, 0.88, 1),
            contype=1,
            conaffinity=0,
        )
    model = spec.compile()
    qpos = model.qpos0.copy()
    for name, position in home.items():
        qpos[model.joint(f"robot/{name}").qposadr[0]] = position
    ctrl = qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    spec.add_key(name="home", qpos=qpos, ctrl=ctrl)
    return Scene(spec, torch_stream=True, key="home", njmax=144, step_refresh="kinematics")


def _driver(sim: Sim) -> SimDriver:
    return SimDriver(sim)


def joint_position(env: Env) -> torch.Tensor:
    """Read absolute joint angles in radians."""
    return env.sim.entity("robot").data.joint_pos


def terrain_depth(env: Env) -> torch.Tensor:
    """Measure the distance in metres along the torso camera's optical axis; 0 where nothing is, as a RealSense."""
    camera = env.cameras["depth"]
    camera.render()
    return torch.nan_to_num(camera.depth, posinf=0.0)


G1_PLATFORMS = EnvConfig(
    num_envs=1,
    dt=0.02,
    scene=build_scene,
    cameras={"depth": RenderConfig("robot/depth", (64, 38), depth=True)},
    devices={"robot": _driver},
    actions=Action(mdp.raw_action, device="robot"),
    observations={
        "state": [Observation(joint_position, pure=True), Observation(mdp.joint_vel, pure=True)],
        "depth": [Observation(terrain_depth)],
    },
    resets={"home": Reset(mdp.reset_sim)},
    terminations={"timeout": Termination.after_steps(50_000)},
)
