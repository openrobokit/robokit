"""Grasp a cube, lift it off the table, and bring the SO100 back to rest."""

from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Env, EnvConfig, Observation, Reset, Reward, Termination, Use
from robokit.sim import RenderConfig, SimDriver
from robokit.tasks.gripper.so100_pick import (
    CUBE_HALF_SIZE,
    DT,
    JointStep,
    build_scene,
    grasp_and_tcp,
    reset_arm_and_cube,
)


def observation(env: Env) -> torch.Tensor:
    """The joints, their targets and the arm's from rest, the grasp, the cube's pose, the gripper, the cube from it."""
    sim = env.sim
    data, robot, cube = sim.data.torch, env.sim.entity("robot").data, env.sim.entity("cube")
    grasped, tcp = grasp_and_tcp(sim)
    cube_pos = cube.data.root_link_pos_w
    rest_error = data.ctrl[:, :-1] - robot.default_joint_pos[:-1]
    return mdp.pack_observation(
        sim.nworld,
        robot.joint_pos,
        data.ctrl,
        rest_error,
        grasped,
        cube_pos,
        data.xquat[:, cube.root_body],
        tcp,
        cube_pos - tcp,
    )


def proprioception(env: Env) -> torch.Tensor:
    """`observation`'s joints, their targets and the arm's from rest."""
    return observation(env)[:, :17]


def reward(env: Env) -> torch.Tensor:
    """Reach the cube, grasp it and bring the arm back to rest; -2 with a jaw on the table."""
    sim = env.sim
    grasped, tcp = grasp_and_tcp(sim)
    rest_distance = (sim.data.torch.ctrl[:, :-1] - sim.entity("robot").data.default_joint_pos[:-1]).norm(dim=1)
    left = sim.get_sensor("fixed_jaw_force_table").norm(dim=1)
    right = sim.get_sensor("moving_jaw_force_table").norm(dim=1)
    touches_table = (left >= 0.01) | (right >= 0.01)
    reward = 1 - (5 * (sim.entity("cube").data.root_link_pos_w - tcp).norm(dim=1)).tanh()
    reward += grasped * (1 + (-2 * rest_distance).exp()) - 2 * touches_table.float()
    return reward


def success(env: Env) -> torch.Tensor:
    """The cube grasped and lifted, the arm's targets within 0.2 rad of rest."""
    sim = env.sim
    grasped, _ = grasp_and_tcp(sim)
    rest_distance = (sim.data.torch.ctrl[:, :-1] - sim.entity("robot").data.default_joint_pos[:-1]).norm(dim=1)
    lifted = sim.entity("cube").data.root_link_pos_w[:, 2] >= CUBE_HALF_SIZE + 0.001
    return grasped & lifted & (rest_distance < 0.2)


SO100_GRASP_CUBE = EnvConfig(
    num_envs=1024,
    dt=DT,
    scene=Build(build_scene, grasp=True),  # the nominal grasp scene: a 25 mm cube
    devices={"arm": SimDriver},
    actions=Action(JointStep.targets, device="arm", clip=1.0),
    components={"action": Use(JointStep, from_targets=True)},
    observations={group: [Observation(observation, pure=True)] for group in ("policy", "critic")},
    rewards={"grasp": Reward(reward, weight=1 / DT)},
    terminations={
        "success": Termination(success),
        "timeout": Termination.after_steps(64),
    },
    resets={"sim": Reset(mdp.reset_sim), "arm_and_cube": Reset(reset_arm_and_cube, span=0.1)},
)

SO100_GRASP_CUBE_RGB = replace(
    SO100_GRASP_CUBE,
    scene=Build(build_scene, grasp=True, pixels=True),  # with a fixed camera
    cameras={"camera": RenderConfig("table_camera", segmentation=True)},
    observations={
        "policy": [Observation(proprioception, pure=True)],
        "critic": [Observation(observation, pure=True)],
        "rgb": [Observation(mdp.rgb)],
    },
)

__all__ = ["SO100_GRASP_CUBE", "SO100_GRASP_CUBE_RGB"]
