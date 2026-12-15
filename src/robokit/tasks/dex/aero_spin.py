"""A palm-up tendon-driven hand spins a cube using seven motor targets."""

import math

import mujoco as mj  # pyright: ignore[reportMissingImports]
import numpy as np
import torch

from robokit import mdp
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import MotorDriver, build_sim
from robokit.xform.numpy import quaternion_apply, quaternion_raw_multiply


class _Calibration:
    """Motor travel and the measured crossed-pulley finger and spring routes."""

    home_joints = (
        1.57335,
        0.347305,
        0.352258,
        1.57303,
        0.400789,
        0.406,
        1.57335,
        0.365219,
        0.370336,
        1.57336,
        0.515229,
        0.520112,
        0.746438,
        0.260182,
        -0.001554,
        1.0748,
    )
    home_targets = (0.09, 0.09, 0.09, 0.09, 0.75, 0.035, 0.1)
    action_scale = (0.02, 0.02, 0.02, 0.02, 0.7, 0.003, 0.012)
    target_limits = ((0.05852, 0.11039),) * 4 + ((-0.1, 1.75), (0.02615, 0.03839), (0.08157, 0.11214))
    springs = (
        (4000, 0.021336), (352, 0.011376), (4000, 0.021336), (352, 0.011376),
        (4000, 0.021336), (352, 0.011376), (4000, 0.021336), (352, 0.011376),
        (1897, 0.013), (4000, 0.021336),
    )  # fmt: skip
    # Neutral length offset and each traversed hinge's pulley radius, anchor clearance and angle.
    paths = (
        (
            0.013693647,
            (
                (0, 0.014040427, 0.00413036, -2.997579041),
                (1, 0.002575751, 0.009888358, -2.597662823),
                (2, 0.008297948, 0.001841357, -2.788318494),
            ),
        ),
        (
            0.015541105,
            (
                (3, 0.014191435, 0.004165461, -2.997779426),
                (4, 0.002914121, 0.009210836, -2.56871881),
                (5, 0.008292395, 0.001479061, -2.723393231),
            ),
        ),
        (
            0.015273217,
            (
                (6, 0.013893638, 0.003885779, -2.983877959),
                (7, 0.002885405, 0.009529518, -2.588464218),
                (8, 0.008311746, 0.001573319, -2.744275742),
            ),
        ),
        (
            0.032157577,
            (
                (9, 0.01410631, 0.001418434, -2.584200468),
                (10, 0.002942678, 0.009144813, -2.564503295),
                (11, 0.008312183, 0.000137692, -2.13042547),
            ),
        ),
        (0.026215329, ((13, 0.007237033, 0.006122675, -0.943860297),)),
        (
            0.062083905,
            (
                (13, 0.002607307, 0.000962756, 1.099863493),
                (14, 0.005297646, 0.004026632, -1.904801493),
                (15, 0.010302105, 0.002838474, -2.558293724),
            ),
        ),
        (0.029800827, ((1, 0.002712616, 0.00148014, 1.39999986),)),
        (0.001612442, ((0, 0.002566584, 0.002350179, 1.32670102),)),
        (0.02980147, ((4, 0.002716563, 0.001475422, 1.4),)),
        (0.00150936, ((3, 0.002568135, 0.002386685, 1.341076155),)),
        (0.029800937, ((7, 0.002711726, 0.001480868, 1.3999993),)),
        (0.001362988, ((6, 0.00257294, 0.002430591, 1.364263842),)),
        (0.029802352, ((10, 0.00271548, 0.001475939, 1.399999888),)),
        (0.001715873, ((9, 0.002553855, 0.00232341, 1.314838901),)),
        (6.27e-06, ((13, 0.00567609, 0.006102356, 1.161541802),)),
        (0.031285256, ((14, 0.004495123, 0.000910641, 0.334164403),)),
    )


def _build_spec() -> mj.MjSpec:
    """Build the measured finger layout and a primitive palm with actual pulley paths; numeric `aero_spin/shifts`."""
    model = mj.MjSpec()
    model.compiler.degree = False
    model.option.timestep = 0.01
    model.option.iterations = 5
    model.option.ls_iterations = 8
    model.option.disableflags |= mj.mjtDisableBit.mjDSBL_EULERDAMP
    g = mj.mjtGeom
    model.worldbody.add_geom(
        name="floor", type=g.mjGEOM_PLANE, size=(1, 1, 0.01), pos=(0, 0, -0.25), contype=2, conaffinity=2
    )
    palm = model.worldbody.add_body(
        name="robot/palm", pos=(0.04, 0.01, -0.045), quat=(0.4056, -0.5792, 0.5792, -0.4056)
    )
    skin = {
        "friction": (0.2, 0.005, 0.0001),
        "solref": (0.02, 1.5),
        "solimp": (0.9, 0.99, 0.001, 0.5, 2),
        "rgba": (0.34, 0.37, 0.42, 1),
    }
    palm.add_geom(
        name="palm_base", type=g.mjGEOM_BOX, size=(0.027, 0.010, 0.020), pos=(-0.008, -0.014, 0.023), mass=0.12, **skin
    )
    palm.add_geom(
        name="palm_face",
        type=g.mjGEOM_BOX,
        size=(0.040, 0.011, 0.025),
        pos=(0.001, -0.013, 0.064),
        quat=(math.cos(0.05), -math.sin(0.05), 0, 0),
        mass=0.24,
        **skin,
    )
    hinges = []
    finger = (
        ((0, 0, 0.0034), (1, 0, 0, 0), (0.012, 0.027), 0.006),
        ((0, -0.0015, 0.043), (1, 0.0087, 0, 0), (0.001, 0.011), 0.0024),
        ((0, 0.0004, 0.022), (1, 0, 0, 0), (0.002, 0.018), 0.0031),
    )
    thumb_parts = (
        ((0.0263, -0.0175, 0.0296), (0.5792, -0.4056, 0.4056, -0.5792), (0.003, 0.018), 0.009),
        ((-0.0025, 0.012, 0.0198), (0.988, 0.0528, -0.0583, 0.1321), (0.004, 0.029), 0.0103),
        ((0, 0.0014, 0.036), (1, 0, 0, 0), (0.004, 0.024), 0.0058),
        ((0, 0.0005, 0.03), (1, 0, 0, 0), (0.004, 0.022), 0.0069),
    )
    for tag, mount in (
        ("index", (+0.0315, -0.0042, 0.100, +1)),
        ("middle", (+0.0085, -0.003, 0.1006, 0)),
        ("ring", (-0.0145, -0.0042, 0.100, -1)),
        ("pinky", (-0.037, -0.0066, 0.087, -2)),
        ("thumb", None),
    ):
        thumb = mount is None
        if mount is None:
            parent, parts, limits = palm, thumb_parts, (math.radians(100), 0.956, math.pi / 2, math.pi / 2)
            axes, dampings = ((0, 1, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)), (0.02,) * 4
        else:
            x, y, z0, tilt = mount
            palm.add_geom(
                name=f"{tag}_base", type=g.mjGEOM_SPHERE, size=(0.006, 0, 0), pos=(x, y, z0 - 0.004), mass=0, **skin
            )
            parent = palm.add_body(
                name=f"robot/{tag}_mount",
                pos=(x, y, z0),
                quat=(math.sqrt(1 - (0.0262 * tilt) ** 2 - (0.01745 * tilt) ** 2), 0, 0.0262 * tilt, -0.01745 * tilt),
            )
            parts, limits, axes, dampings = finger, (math.pi / 2,) * 3, ((1, 0, 0),) * 3, (0.10, 0.05, 0.05)
        for k, ((pos, quat, extent, mass), limit, axis, damping) in enumerate(zip(parts, limits, axes, dampings)):
            name = f"robot/{tag}_{k}"
            body = parent.add_body(name=name, pos=pos, quat=quat)
            body.add_joint(
                name=name,
                type=mj.mjtJoint.mjJNT_HINGE,
                axis=axis,
                range=(0, limit),
                limited=True,
                armature=0.00156,
                damping=damping,
                frictionloss=0.02,
            )
            a, b = extent
            radius = 0.008 if thumb else 0.0054
            depth = -0.002 if thumb else (-0.003, -0.001, 0)[k]
            body.add_geom(
                name=f"link_{name}",
                type=g.mjGEOM_CAPSULE,
                size=(radius, 0, 0),
                fromto=(0, depth, a, 0, depth, b),
                mass=mass,
                contype=int(k < len(parts) - 1),
                conaffinity=int(k < len(parts) - 1),
                **skin,
            )
            hinges.append((parent, body))
            if k < 2:
                model.add_exclude(bodyname1="robot/palm", bodyname2=name)
            parent = body
        pad_y, pad_z = (-0.002, 0.015) if thumb else (-0.003, 0.014)
        box = (0.008, 0.006, 0.012) if thumb else (0.005, 0.005, 0.010)
        parent.add_geom(name=f"{tag}_pad", type=g.mjGEOM_BOX, size=box, pos=(0, pad_y, pad_z), mass=0, **skin)
        parent.add_site(
            name=f"{tag}_tip",
            pos=(0, -0.004 if thumb else -0.003, 0.027 if thumb else 0.023),
            size=(0.001, 0, 0),
            group=3,
        )
        coupling = model.add_equality(
            name=f"{tag}_couple",
            type=mj.mjtEq.mjEQ_JOINT,
            name1=f"robot/{tag}_{len(parts) - 2}",
            name2=f"robot/{tag}_{len(parts) - 1}",
            solref=(0.02, 1.0),
        )
        coupling.data[:5] = (0, 1, 0, 0, 0)
    cube = model.worldbody.add_body(name="cube", pos=(0.10, 0, 0.05))
    cube.add_freejoint(name="cube")
    cube.add_geom(
        name="cube",
        type=g.mjGEOM_BOX,
        size=(0.025,) * 3,
        mass=0.0692,
        friction=(0.3, 0.05, 0.0001),
        conaffinity=2,
        rgba=(0.72, 0.3, 0.1, 1),
    )
    model.worldbody.add_light(pos=(0.4, 0, 0.8), dir=(-0.3, 0, -0.8))
    model.worldbody.add_site(name="grasp", pos=(0.11, 0, 0), size=(0.001, 0, 0), group=3)

    routes = []
    for index, (offset, segments) in enumerate(_Calibration.paths):
        name = f"cable_{index}"
        tendon = model.add_tendon(name=name, width=0.001, group=3)
        nominal_length = offset
        for num, (hinge, radius, clearance, angle) in enumerate(segments):
            parent, child = hinges[hinge]
            origin, q_wxyz_parent_child = np.array(child.pos), np.array(child.quat)
            anchor_radius = radius + clearance
            parent_offset = quaternion_apply(q_wxyz_parent_child, np.array([0, anchor_radius, 0]))
            start, end, guide = (f"{name}_{num}_{suffix}" for suffix in ("start", "end", "guide"))
            parent.add_site(name=start, pos=origin + parent_offset, size=(0.001, 0, 0), group=3)
            child.add_site(
                name=end, pos=(0, anchor_radius * math.cos(angle), anchor_radius * math.sin(angle)),
                size=(0.001, 0, 0), group=3,
            )  # fmt: skip
            q_wxyz_parent_guide = quaternion_raw_multiply(q_wxyz_parent_child, np.array([2**-0.5, 0, 2**-0.5, 0]))
            parent.add_geom(
                name=guide, type=g.mjGEOM_CYLINDER, size=(radius, 0.001), pos=origin, quat=q_wxyz_parent_guide,
                contype=0, conaffinity=0, mass=0, group=3,
            )  # fmt: skip
            tendon.wrap_site(start)
            tendon.wrap_geom(guide, "")
            tendon.wrap_site(end)
            threshold = 2 * math.acos(radius / anchor_radius)
            if abs(angle) < threshold:
                nominal_length += 2 * anchor_radius * math.sin(abs(angle) / 2)
            else:
                nominal_length += 2 * math.sqrt(anchor_radius**2 - radius**2) + (abs(angle) - threshold) * radius
        routes.append((tendon, nominal_length))

    # The motors and springs use the measured length origin, including the constant travel between two guides.
    check = model.compile()
    ten_length = build_sim(check, "mujoco", 1, cpu_state=True).data.ten_length.numpy()[0]
    shifts = [ten_length[check.tendon(tendon.name).id] - length for tendon, length in routes]
    for (tendon, _), shift, (strength, rest) in zip(routes[6:], shifts[6:], _Calibration.springs):
        tendon.stiffness[0] = strength
        tendon.springlength[:] = [rest + shift, rest + shift]
    drive_routes = (0, 1, 2, 3, None, 4, 5)
    home_control = []
    for drive, (route, limits, home) in enumerate(
        zip(drive_routes, _Calibration.target_limits, _Calibration.home_targets)
    ):
        mode = mj.mjtTrn.mjTRN_JOINT if route is None else mj.mjtTrn.mjTRN_TENDON
        target = "robot/thumb_0" if route is None else routes[route][0].name
        shift = 0.0 if route is None else shifts[route]
        motor = model.add_actuator(
            name=f"motor_{drive}", target=target, trntype=mode, ctrllimited=True, ctrlrange=np.array(limits) + shift
        )
        motor.set_to_position(kp=1.0 if route is None else 10000.0)
        home_control.append(home + shift)
    model.add_key(name="home", qpos=(*_Calibration.home_joints, 0.10, 0, 0.05, 1, 0, 0, 0), ctrl=home_control)
    model.add_numeric(name="aero_spin/shifts", data=shifts[:6])  # each cable's measured length origin
    return model


def build_scene() -> Scene:
    """Build the hand, cube and motor measurements on the configured physics."""
    return Scene(
        _build_spec(), torch_stream=True, key="home", cpu_state=True, step_refresh=True, njmax=128
    )  # entities "robot" (the hand) and "cube"


def reset_hand_and_cube(env: Env, mask: torch.Tensor):
    """Sample the hand near home and the cube's pose just above the palm."""
    mdp.reset_sim(env, mask)
    hand, cube = env.sim.entity("robot"), env.sim.entity("cube")
    q = hand.data.default_joint_pos + 0.1 * torch.randn_like(hand.data.joint_pos, dtype=torch.float32)
    q = q.clamp(*hand.data.soft_joint_pos_limits.T)
    hand.write_joint_state_to_sim(q, torch.zeros_like(q), mask)
    n = env.num_envs
    t_world_cube = cube.data.default_root_state[:3] + 0.02 * (torch.rand(n, 3, device=env.device) - 0.5)
    q_wxyz_world_cube = torch.nn.functional.normalize(torch.randn(n, 4, device=env.device), dim=1)
    cube.write_root_link_pose_to_sim(torch.cat((t_world_cube, q_wxyz_world_cube), 1), mask)
    env.sim.forward()


class Actor(Component):
    """The six noisy cable lengths, swivel angle, and the action preceding the last physics step; the motors' home."""

    def __init__(self, env: Env):
        mjm, data = env.sim.mjm, env.sim.data.torch.qpos
        self.value = torch.zeros(env.num_envs, 14, device=env.device)
        self.tips = [mjm.site(f"{tag}_tip").id for tag in ("index", "middle", "ring", "pinky", "thumb")]
        self.cables = [mjm.tendon(f"cable_{index}").id for index in range(6)]
        self.shifts = data.new_tensor(mjm.numeric("aero_spin/shifts").data)
        """Each cable's measured length origin."""
        self.home_control = data.new_tensor(mjm.key("home").ctrl)
        self.scale = data.new_tensor(_Calibration.action_scale)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Drive the measured absolute cable lengths and thumb swivel from seven actions."""
        return self.home_control + self.scale * action

    def observe(self, env: Env) -> torch.Tensor:
        data = env.sim.data.torch
        length = data.ten_length[:, self.cables] - self.shifts
        angle = env.sim.entity("robot").data.joint_pos[:, 12:13]
        elapsed = env.steps[:, None] > 0
        length = torch.where(elapsed, length, 0.0) + 0.01 * (torch.rand_like(length) - 0.5)
        angle = torch.where(elapsed, angle, 0.0) + 0.1 * (torch.rand_like(angle) - 0.5)
        return self.value.copy_(torch.cat((length, angle, env.last_action), dim=1))

    def critic_state(self, env: Env) -> torch.Tensor:
        """Append physical joints, contact sites, actuator force and cube state to the actor input."""
        robot, cube, data = env.sim.entity("robot"), env.sim.entity("cube"), env.sim.data.torch
        grasp = data.site_xpos[:, env.sim.mjm.site("grasp").id]
        tips = data.site_xpos[:, self.tips] - grasp[:, None]
        velocity = cube.data.root_link_vel_w
        return mdp.pack_observation(
            env.num_envs, self.value, robot.data.joint_pos, robot.data.joint_vel, data.actuator_force,
            tips, grasp - cube.data.root_link_pos_w, data.xquat[:, cube.root_body], velocity[:, 3:], velocity[:, :3],
        )  # fmt: skip


def angular_speed(env: Env) -> torch.Tensor:
    """Signed cube angular speed about the vertical world axis."""
    return env.sim.entity("cube").data.root_link_vel_w[:, 5]


def dropped(env: Env) -> torch.Tensor:
    """Whether the cube's center is below the hand."""
    return env.sim.entity("cube").data.root_link_pos_w[:, 2] < -0.05


AERO_SPIN = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(Actor.targets, device="motors"),
    components={"actor": Actor},
    observations={"policy": [Observation(Actor.observe)], "critic": [Observation(Actor.critic_state)]},
    rewards={
        "spin": Reward(angular_speed, weight=1.0),
        "drop": Reward(dropped, weight=-100.0),
        "action_rate": Reward(mdp.action_rate_l2, weight=-1.0),
    },
    terminations={"drop": Termination(dropped), "timeout": Termination.after_steps(500)},
    resets={"hand_and_cube": Reset(reset_hand_and_cube)},
    reset_kinematics=False,
)


__all__ = ["AERO_SPIN"]
