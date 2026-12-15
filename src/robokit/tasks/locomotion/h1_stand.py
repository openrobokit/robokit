"""Keep a Unitree H1's pelvis at standing height."""

from typing import Optional

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import SimDriver, mjcf_scene


_JOINTS = (
    "left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint",
    *(
        f"{side}_{joint}_joint"
        for joint in ("hip_roll", "shoulder_pitch", "hip_pitch", "shoulder_roll", "knee", "shoulder_yaw", "ankle", "elbow")
        for side in ("left", "right")
    ),
)  # fmt: skip
_REST = {
    f"{side}_{joint}_joint": angle
    for joint, angle in (("hip_pitch", -0.4), ("knee", 0.8), ("ankle", -0.4))
    for side in ("left", "right")
}


def build_scene(*, device: Optional[str] = None) -> Scene:
    """Load H1 with absolute joint position drives and a narrow standing-height success interval."""
    from robokit.assets.robots.humanoids.unitree_h1 import URDF_PATH

    robot = mjcf_scene.build_robot_spec(URDF_PATH, prefix="robot/")
    for mesh in robot.meshes:
        mesh.file = str(URDF_PATH.parent / mesh.file)
    robot.body("robot/pelvis").add_freejoint(name="robot/root")
    scene = mjcf_scene.build_scene_spec([(robot, (0, 0, 0.975, 1, 0, 0, 0))], timestep=0.01)
    for joint in _JOINTS:
        target = f"robot/{joint}"
        actuator = scene.add_actuator(name=joint, target=target, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=1000, kv=100)
        actuator.ctrlrange = scene.joint(target).range
        actuator.forcerange = (-100, 100)
    model = mjcf_scene.compile_with_lighting(scene)
    return Scene(model, device=device, cpu_state=True, step_refresh=True)


class Joints(Component):
    """The driven joints' qpos and qvel addresses, in command order, and their rest angles."""

    def __init__(self, env: Env):
        mjm, qpos = env.sim.mjm, env.sim.data.torch.qpos
        self.q_adr = torch.tensor([int(mjm.joint(f"robot/{name}").qposadr[0]) for name in _JOINTS], device=qpos.device)
        self.qd_adr = torch.tensor([int(mjm.joint(f"robot/{name}").dofadr[0]) for name in _JOINTS], device=qpos.device)
        self.home = qpos.new_tensor([_REST.get(name, 0.0) for name in _JOINTS])

    def observe(self, env: Env) -> torch.Tensor:
        """Read joint positions and rates in command order."""
        data = env.sim.data.torch
        return mdp.pack_observation(env.num_envs, data.qpos[:, self.q_adr], data.qvel[:, self.qd_adr])


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    joints = env.component(Joints)
    q[:, joints.q_adr] = joints.home + q[:, 7:].normal_(std=0.05, generator=rng)
    return q


def standing(env: Env) -> torch.Tensor:
    """The pelvis is between 0.8 and 1.2 meters above the floor."""
    z = env.sim.data.torch.qpos[:, 2]
    return (z > 0.8) & (z < 1.2)


def fell(env: Env) -> torch.Tensor:
    """The pelvis left the standing interval."""
    return ~standing(env)


H1_STAND = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,
    devices={"drives": SimDriver},
    actions=Action(mdp.raw_action, device="drives"),
    observations={
        "policy": [Observation(Joints.observe, pure=True)],
        "critic": [Observation(Joints.observe, pure=True)],
    },
    rewards={"standing": Reward(standing, weight=20)},
    terminations={"timeout": Termination.after_steps(1000), "fell": Termination(fell)},
    components={"joints": Joints, "joint_state": Use(mdp.SampleJointState, positions=_positions)},
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
)
