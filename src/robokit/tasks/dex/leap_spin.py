"""Spin a cube about the vertical axis with a LEAP hand."""

import itertools
import re

import mujoco  # pyright: ignore[reportMissingImports]
import torch

from robokit import mdp
from robokit.assets.robots.end_effectors import leap_hand
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SimDriver, mjcf_scene
from robokit.tasks.dex.reorient import DT, LEAP, PHYSICS


def _build_spec() -> mujoco.MjSpec:
    """The palm-up LEAP hand, padded fingertips, and a cube in reach."""
    # --- the hand's URDF links with soft contacts and padded fingertips ---
    hand_spec = mjcf_scene.build_robot_spec(leap_hand.URDF_PATH_RIGHT, prefix="robot/")
    for body in hand_spec.bodies:
        for index, geom in enumerate(list(body.geoms)):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:  # the URDF's fingertip meshes: replaced by the pads below
                hand_spec.delete(geom)
                continue
            geom.name = f"{body.name}_{index}"
            geom.friction = [0.2, 0.005, 0.0001]
            geom.solref = [0.02, 1.5]
            geom.solimp = [0.9, 0.99, 0.001, 0.5, 2.0]
    # fingertip pads: boxes on the distal links, named as the sites at their tips (pad pos, pad quat, tip pos)
    finger = ((-0.0013, -0.0336, 0.0145), (0.7036, 0.7096, -0.0292, -0.0252), (0, -0.05, 0.015))
    thumb = ((-0.0013, -0.0456, -0.0145), (0.7081, 0.7051, -0.0295, -0.0244), (0, -0.06, -0.015))
    distal = {"if_tip": "fingertip", "mf_tip": "fingertip_2", "rf_tip": "fingertip_3", "th_tip": "thumb_fingertip"}
    for tip, link in distal.items():
        pad_pos, pad_quat, tip_pos = thumb if tip == "th_tip" else finger
        body = hand_spec.body(f"robot/{link}")
        body.add_geom(
            name=f"robot/{tip}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.01, 0.012, 0.016],
            pos=pad_pos,
            quat=pad_quat,
            friction=[0.7, 0.05, 0.0002],
            solref=[0.02, 1.5],
            solimp=[0.9, 0.99, 0.001, 0.5, 2.0],
        )
        body.add_site(name=f"robot/{tip}", pos=tip_pos)
    # damped joints with geared-motor limits
    for joint in hand_spec.joints:
        joint.damping = [0.2, 0.0, 0.0]
        joint.armature = 0.00149376
        joint.frictionloss = 0.02
        joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
        joint.actfrcrange = [-0.2196, 0.2196]  # N m
    # --- the hand palm up, the cube above it, a goal marker, a grasp site ---
    T_world_base = (0.0318, 0.0075, -0.0272, 0.0, 0.8184, 0.0, 0.5746)  # the URDF base, palm up, fingers along +x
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
    scene_spec.worldbody.add_site(name="grasp_site", pos=[0.11, 0.0, 0.03])
    for joint in hand_spec.joints:
        actuator = scene_spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=3.0, inheritrange=True)
    # the palm touches only the fingertips, the finger bases never touch each other
    bases = r"robot/(mcp_joint|pip|dip|thumb_temp_base|thumb_pip|thumb_dip)(_\d)?"
    for body in hand_spec.bodies:
        if re.fullmatch(bases, body.name):
            scene_spec.add_exclude(bodyname1="robot/palm_lower", bodyname2=body.name)
    knuckles = ["robot/mcp_joint", "robot/mcp_joint_2", "robot/mcp_joint_3", "robot/thumb_temp_base"]
    for first, second in itertools.combinations(knuckles, 2):
        scene_spec.add_exclude(bodyname1=first, bodyname2=second)
    home = [0.8, 0.0, 0.8, 0.8] * 3 + [0.8, 0.8, 0.8, 0.0]  # rad: index, middle, ring (mcp, rot, pip, dip), thumb
    cube_home = [0.1, 0.0, 0.05, 0.810967, -0.00262895, -0.585086, -0.000254303]
    scene_spec.add_key(
        name="home", qpos=home + cube_home, ctrl=home, mpos=[0.25, 0.16, 0.0], mquat=[1.0, 0.0, 0.0, 0.0]
    )
    scene_spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    return scene_spec


def build_scene() -> Scene:
    """Build the palm-up cube scene with angular and linear velocity sensors."""
    spec = _build_spec()
    for geom in spec.body("goal").geoms:
        geom.rgba[3] = 0
    for name, kind in (
        ("cube_angular_velocity", mujoco.mjtSensor.mjSENS_FRAMEANGVEL),
        ("cube_linear_velocity", mujoco.mjtSensor.mjSENS_FRAMELINVEL),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_XBODY, objname="cube")
    return Scene(
        PHYSICS.apply(spec), torch_stream=True, key="home", njmax=200, nconmax=30
    )  # entities "robot" (the hand) and "cube"


def targets(env: Env, action: torch.Tensor) -> torch.Tensor:
    """Convert actions to absolute targets around the hand's home pose."""
    return env.sim.entity("robot").data.default_joint_pos + 0.6 * action


class Actor(Component):
    """Observe noisy absolute joint angles and the action preceding the last physics step; the hand's resets."""

    def __init__(self, env: Env):
        robot = env.sim.entity("robot")
        self.value = torch.empty((env.num_envs, 2 * len(env.action_names)), device=env.device)
        self.fingertips = robot.find_sites(list(LEAP["pads"]))
        """The fingertip sites among the hand's."""
        self.control_limits = torch.tensor(env.sim.mjm.actuator_ctrlrange, dtype=torch.float32, device=robot.device)

    def reset_hand_and_cube(self, env: Env, mask: torch.Tensor):
        """Reset the hand around its home pose and sample the cube's pose above the palm."""
        mdp.reset_sim(env, mask)
        robot, cube = env.sim.entity("robot"), env.sim.entity("cube")
        hand = robot.data.default_joint_pos + 0.1 * torch.randn_like(robot.data.joint_pos)
        low, high = self.control_limits.T
        hand = hand.clamp(low, high)
        robot.write_joint_state_to_sim(hand, torch.zeros_like(hand), mask)
        env.devices["hand"].send_command(torch.where(mask[:, None], hand, robot.data.joint_pos_target))
        center = cube.data.default_root_state[:3]
        position = center + 0.02 * (torch.rand_like(cube.data.root_link_pos_w) - 0.5)
        orientation = torch.randn((env.num_envs, 4), device=env.device, dtype=position.dtype)
        orientation = torch.nn.functional.normalize(orientation, dim=1)
        cube.write_root_link_pose_to_sim(torch.cat((position, orientation), 1), mask)
        cube.write_root_link_velocity_to_sim(torch.zeros_like(cube.data.root_link_vel_w), mask)
        env.sim.forward()

    def observe(self, env: Env) -> torch.Tensor:
        q = mdp.measurement(env, device="hand")
        q_noisy = q + 0.1 * (torch.rand_like(q) - 0.5)
        self.value = torch.cat((q_noisy, env.last_action), dim=1)
        return self.value

    def critic_state(self, env: Env) -> torch.Tensor:
        """Append ground-truth joints, fingertip positions, and cube pose and velocity to the policy's observation."""
        robot, cube, data = env.sim.entity("robot").data, env.sim.entity("cube"), env.sim.data.torch
        site = env.sim.mjm.site("grasp_site").id
        origin = data.site_xpos[:, site]
        basis = data.site_xmat[:, site]
        tips = (robot.site_pos_w[:, self.fingertips] - origin[:, None]) @ basis
        return torch.cat(
            (
                self.value,
                robot.joint_pos,
                robot.joint_vel,
                data.actuator_force,
                tips.flatten(1),
                origin - cube.data.root_link_pos_w,
                data.xquat[:, cube.root_body],
                env.sim.get_sensor("cube_angular_velocity"),
                env.sim.get_sensor("cube_linear_velocity"),
            ),
            dim=1,
        )


def angular_speed(env: Env) -> torch.Tensor:
    """The cube's signed vertical angular speed in rad/s."""
    return env.sim.get_sensor("cube_angular_velocity")[:, 2]


def dropped(env: Env) -> torch.Tensor:
    """Whether the cube fell below the hand."""
    return env.sim.entity("cube").data.root_link_pos_w[:, 2] < -0.05


LEAP_SPIN = EnvConfig(
    num_envs=4096,
    dt=DT,
    scene=build_scene,
    devices={"hand": SimDriver},
    actions=Action(targets, device="hand"),
    components={"actor": Actor},
    observations={"policy": [Observation(Actor.observe)], "critic": [Observation(Actor.critic_state)]},
    rewards={"spin": Reward(angular_speed, weight=1.0), "drop": Reward(dropped, weight=-100.0)},
    terminations={"drop": Termination(dropped), "timeout": Termination.after_steps(500)},
    resets={"hand_and_cube": Reset(Actor.reset_hand_and_cube)},
    reset_kinematics=False,
)


__all__ = ["LEAP_SPIN"]
