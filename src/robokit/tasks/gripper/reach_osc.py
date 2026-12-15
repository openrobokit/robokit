"""Reach a sampled pose with end-effector impedance and Panda joint efforts."""

import math
from dataclasses import replace

import torch

from robokit import mdp
from robokit.env import Action, Build, Component, Env, Reset
from robokit.sim import Sim, SimDriver
from robokit.tasks.gripper.reach import PANDA_REACH, PoseTarget, build_scene


class ImpedanceDriver(SimDriver):
    """Accept an absolute pose and one stiffness command for each Cartesian axis."""

    def __init__(self, sim: Sim):
        super().__init__(sim)
        self.joint_names = (
            "x",
            "y",
            "z",
            "qw",
            "qx",
            "qy",
            "qz",
            "kx",
            "ky",
            "kz",
            "krx",
            "kry",
            "krz",
        )


class ImpedanceTarget(Component):
    """Compute joint efforts for Cartesian pose tracking and posture stabilization."""

    def __init__(self, env: Env):
        robot = env.sim.entity("robot")
        self.joints = robot.joint_ids[:7]
        self.tip = env.sim.mjm.body("robot/panda_hand").id
        self.center = robot.data.soft_joint_pos_limits[:7].mean(1)
        self.effort_limit = self.center.new_tensor((87.0,) * 4 + (12.0,) * 3)
        self.regularizer = torch.eye(6, device=env.device) * 1e-5
        # The seven arm joints form the first block of the lower-triangular inertia.
        dofs = torch.arange(7, device=env.device)
        row = torch.maximum(dofs[:, None], dofs)
        self.mass_index = row * (row + 1) // 2 + torch.minimum(dofs[:, None], dofs)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Track the pose and return efforts within the arm's torque limits."""
        env.sim.forward()
        data = env.sim.data.torch
        point = data.xpos[:, self.tip]
        axes = data.xaxis[:, self.joints]
        lever = point[:, None] - data.xanchor[:, self.joints]
        jacobian = torch.cat((torch.linalg.cross(axes, lever, dim=2), axes), dim=2).transpose(1, 2)
        qd = data.qvel[:, :7, None]
        position = action[:, :3] - point
        orientation = PoseTarget.orientation_error(data.xquat[:, self.tip], action[:, 3:7])
        error = torch.cat((position, orientation), dim=1)
        stiffness = (100.0 * action[:, 7:]).clamp(50.0, 200.0)
        acceleration = (stiffness * error)[..., None] - 2.0 * stiffness.sqrt()[..., None] * (jacobian @ qd)
        posture = 10.0 * (self.center - data.qpos[:, :7])[..., None] - (2.0 * math.sqrt(10.0)) * qd
        mass = data.M[:, self.mass_index]
        inverse_task_mass = jacobian @ torch.linalg.solve_ex(mass, jacobian.mT)[0]
        force = torch.linalg.solve_ex(inverse_task_mass + self.regularizer, acceleration - jacobian @ posture)[0]
        torque = (mass @ posture + jacobian.mT @ force).squeeze(-1)
        return torque.clamp(-self.effort_limit, self.effort_limit)


PANDA_REACH_OSC = replace(
    PANDA_REACH,
    scene=Build(build_scene, gravity_compensation=True, torque=True),
    devices={"arm": ImpedanceDriver},
    actions=Action(ImpedanceTarget.targets, device="arm"),
    components={**PANDA_REACH.components, "action": ImpedanceTarget},
    observations={group: terms[2:] for group, terms in PANDA_REACH.observations.items()},
    resets={
        "sim": Reset(mdp.reset_sim),
        "arm": Reset(mdp.reset_joints, offset=(0.1,) * 7 + (0.0, 0.0)),
        "goal": PANDA_REACH.resets["goal"],
    },
)
