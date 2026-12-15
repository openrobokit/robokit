"""Fish balance and swimming."""

from dataclasses import replace
from typing import TYPE_CHECKING, Dict, Optional

import torch
from mujoco import MjSpec, mjtBias, mjtCamLight, mjtGeom, mjtJoint, mjtLimited, mjtObj, mjtSensor, mjtTrn  # pyright: ignore[reportMissingImports]

from robokit import mdp
from robokit.env import Action, Build, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import MotorDriver, mjcf_scene
from robokit.xform.utils import quaternion_to_matrix


if TYPE_CHECKING:
    from robokit.sim import Sim


def build_spec() -> MjSpec:
    """Construct the fish scene."""
    spec = mjcf_scene.procedural_spec("fish", 0.004, disabled=("gravity", "constraint"), density=5000, skybox_last=True)
    defaults = mjcf_scene.main_defaults(spec)
    defaults.actuator.ctrllimited = mjtLimited.mjLIMITED_TRUE
    fish_defaults = spec.add_default("fish", defaults)
    fish_defaults.joint.type = mjtJoint.mjJNT_HINGE
    fish_defaults.joint.limited = mjtLimited.mjLIMITED_FALSE
    fish_defaults.joint.range[:2] = (-60, 60)
    mjcf_scene.joint_dynamics(fish_defaults, damping=2e-05)
    fish_defaults.joint.solref_limit[:2] = (0.1, 1)
    fish_defaults.joint.solimp_limit[:3] = (0, 0.8, 0.1)
    fish_defaults.geom.material = "self"
    world = spec.worldbody
    world.add_camera(
        name="tracking_top", pos=(0, 0, 1), xyaxes=(1, 0, 0, 0, 1, 0), mode=mjtCamLight.mjCAMLIGHT_TRACKCOM
    )
    world.add_camera(
        name="tracking_x",
        pos=(-0.3, 0, 0.2),
        xyaxes=(0, -1, 0, 0.342, 0, 0.94),
        fovy=60,
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    world.add_camera(
        name="tracking_y",
        pos=(0, -0.3, 0.2),
        xyaxes=(1, 0, 0, 0, 0.342, 0.94),
        fovy=60,
        mode=mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    world.add_camera(name="fixed_top", pos=(0, 0, 5.5), fovy=10)
    world.add_geom(name="ground", type=mjtGeom.mjGEOM_PLANE, size=(0.5, 0.5, 0.1), material="grid")
    world.add_geom(name="target", type=mjtGeom.mjGEOM_SPHERE, pos=(0, 0.4, 0.1), size=(0.04, 0, 0), material="target")
    torso = world.add_body(name="torso", pos=(0, 0, 0.1), childclass="fish")
    torso.add_light(
        default=fish_defaults,
        name="light",
        diffuse=(0.6, 0.6, 0.6),
        pos=(0, 0, 0.5),
        dir=(0, 0, -1),
        specular=(0.3, 0.3, 0.3),
        mode=mjtCamLight.mjCAMLIGHT_TRACK,
    )
    torso.add_joint(
        default=fish_defaults, name="root", type=mjtJoint.mjJNT_FREE, damping=0, limited=mjtLimited.mjLIMITED_FALSE
    )
    torso.add_site(default=fish_defaults, name="torso", rgba=(0, 0, 0, 0)).size[:1] = 0.01
    torso.add_geom(
        default=fish_defaults,
        name="eye",
        type=mjtGeom.mjGEOM_ELLIPSOID,
        pos=(0, 0.055, 0.015),
        size=(0.008, 0.012, 0.008),
        euler=(-10, 0, 0),
        material="eye",
        mass=0,
    )
    torso.add_camera(default=fish_defaults, name="eye", pos=(0, 0.06, 0.02), xyaxes=(1, 0, 0, 0, 0, 1))
    torso.add_geom(
        default=fish_defaults,
        name="mouth",
        type=mjtGeom.mjGEOM_CAPSULE,
        fromto=(0, 0.079, 0, 0, 0.07, 0),
        size=(0.005, 0, 0),
        material="effector",
        mass=0,
    )
    torso.add_geom(
        default=fish_defaults,
        name="lower_mouth",
        type=mjtGeom.mjGEOM_CAPSULE,
        fromto=(0, 0.079, -0.004, 0, 0.07, -0.003),
        size=(0.0045, 0, 0),
        material="effector",
        mass=0,
    )
    torso.add_geom(default=fish_defaults, name="torso", type=mjtGeom.mjGEOM_ELLIPSOID, size=(0.01, 0.08, 0.04), mass=0)
    torso.add_geom(
        default=fish_defaults,
        name="back_fin",
        type=mjtGeom.mjGEOM_ELLIPSOID,
        size=(0.001, 0.03, 0.015),
        pos=(0, -0.03, 0.03),
        material="effector",
        mass=0,
    )
    torso.add_geom(
        default=fish_defaults, name="torso_massive", type=mjtGeom.mjGEOM_BOX, size=(0.002, 0.06, 0.03), group=4
    )
    tail1 = torso.add_body(name="tail1", pos=(0, -0.09, 0))
    tail1.add_joint(default=fish_defaults, name="tail1", axis=(0, 0, 1), pos=(0, 0.01, 0))
    tail1.add_joint(default=fish_defaults, name="tail_twist", axis=(0, 1, 0), pos=(0, 0.01, 0), range=(-30, 30))
    tail1.add_geom(default=fish_defaults, name="tail1", type=mjtGeom.mjGEOM_ELLIPSOID, size=(0.001, 0.008, 0.016))
    tail2 = tail1.add_body(name="tail2", pos=(0, -0.028, 0))
    tail2.add_joint(default=fish_defaults, name="tail2", axis=(0, 0, 1), pos=(0, 0.02, 0), stiffness=8e-05)
    tail2.add_geom(default=fish_defaults, name="tail2", type=mjtGeom.mjGEOM_ELLIPSOID, size=(0.001, 0.018, 0.035))
    finright = torso.add_body(name="finright", pos=(0.01, 0, 0))
    finright.add_joint(default=fish_defaults, name="finright_roll", axis=(0, 1, 0))
    finright.add_joint(default=fish_defaults, name="finright_pitch", axis=(1, 0, 0), pos=(0, 0.005, 0))
    finright.add_geom(
        default=fish_defaults,
        name="finright",
        type=mjtGeom.mjGEOM_ELLIPSOID,
        pos=(0.015, 0, 0),
        size=(0.02, 0.015, 0.001),
    )
    finleft = torso.add_body(name="finleft", pos=(-0.01, 0, 0))
    finleft.add_joint(default=fish_defaults, name="finleft_roll", axis=(0, 1, 0))
    finleft.add_joint(default=fish_defaults, name="finleft_pitch", axis=(1, 0, 0), pos=(0, 0.005, 0))
    finleft.add_geom(
        default=fish_defaults,
        name="finleft",
        type=mjtGeom.mjGEOM_ELLIPSOID,
        pos=(-0.015, 0, 0),
        size=(0.02, 0.015, 0.001),
    )
    fins_flap_tendon = spec.add_tendon(name="fins_flap")
    fins_flap_tendon.wrap_joint("finleft_roll", -0.5)
    fins_flap_tendon.wrap_joint("finright_roll", 0.5)
    fins_sym_tendon = spec.add_tendon(name="fins_sym", stiffness=0.0001)
    fins_sym_tendon.wrap_joint("finleft_roll", 0.5)
    fins_sym_tendon.wrap_joint("finright_roll", 0.5)
    for name, target, gain, transmission in (
        ("tail", "tail1", 0.0005, mjtTrn.mjTRN_JOINT),
        ("tail_twist", "tail_twist", 0.0001, mjtTrn.mjTRN_JOINT),
        ("fins_flap", "fins_flap", 0.0003, mjtTrn.mjTRN_TENDON),
        ("finleft_pitch", "finleft_pitch", 0.0001, mjtTrn.mjTRN_JOINT),
        ("finright_pitch", "finright_pitch", 0.0001, mjtTrn.mjTRN_JOINT),
    ):
        actuator = spec.add_actuator(name=name, target=target, trntype=transmission, ctrlrange=(-1, 1))
        if "set_to_position" in dir(actuator):
            actuator.set_to_position(gain)
        else:
            actuator.biastype = mjtBias.mjBIAS_AFFINE
            actuator.gainprm[0], actuator.biasprm[1] = gain, -gain
    spec.add_sensor(name="velocimeter", type=mjtSensor.mjSENS_VELOCIMETER, objtype=mjtObj.mjOBJ_SITE, objname="torso")
    spec.add_sensor(name="gyro", type=mjtSensor.mjSENS_GYRO, objtype=mjtObj.mjOBJ_SITE, objname="torso")
    return spec


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    quat = torch.randn((len(q), 4), device=q.device, dtype=q.dtype, generator=rng)
    q[:, 3:7] = quat / quat.norm(dim=1, keepdim=True)
    q[:, 7:].uniform_(-0.2, 0.2, generator=rng)
    return q


def _target(
    _env: Env,
    _sim: "Sim",
    _ids: torch.Tensor,
    q: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    rng: Optional[torch.Generator],
):
    pos = targets["geom_pos"][: len(q)]
    pos[:, :2].uniform_(-0.4, 0.4, generator=rng)
    pos[:, 2].uniform_(0.1, 0.3, generator=rng)


def build_scene(*, device: Optional[str] = None, target: bool = False) -> Scene:
    """Build the fish simulation for the selected physics backend; `target`: show the swim task's target."""
    model = mjcf_scene.compile_with_lighting(build_spec())
    if not target:
        model.geom("target").rgba[3] = 0
    return Scene(model, device=device, cpu_state=True, compact_contacts=True, step_refresh="kinematics")


def observation(env: Env, swim: bool = False) -> torch.Tensor:
    """The tail and fin joints, the torso's uprightness, the target in the mouth's frame (`swim`) and velocities."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    joints = data.qpos[:, 7:]  # the tail's and fins', after the root's
    upright = quaternion_to_matrix(data.xquat)[:, mjm.body("torso").id, 2, 2]
    if not swim:
        return mdp.pack_observation(env.sim.nworld, joints, upright, data.qvel)
    target_id, mouth_id = mjm.geom("target").id, mjm.geom("mouth").id
    offset = data.geom_xpos[:, target_id] - data.geom_xpos[:, mouth_id]
    target = (offset[:, None, :] @ quaternion_to_matrix(data.geom_xquat[:, mouth_id])).squeeze(1)
    return mdp.pack_observation(env.sim.nworld, joints, upright, target, data.qvel)


def reward(env: Env, swim: bool = False) -> torch.Tensor:
    """An upright torso, and with `swim` the mouth at the target too."""
    data, mjm = env.sim.data.torch, env.sim.mjm
    upright = quaternion_to_matrix(data.xquat)[:, mjm.body("torso").id, 2, 2]
    if not swim:
        return mdp.gaussian(1 - upright, 1.0).float()
    target_id, mouth_id = mjm.geom("target").id, mjm.geom("mouth").id
    offset = data.geom_xpos[:, target_id] - data.geom_xpos[:, mouth_id]
    target = (offset[:, None, :] @ quaternion_to_matrix(data.geom_xquat[:, mouth_id])).squeeze(1)
    radii = mjm.geom_size[[target_id, mouth_id], 0].sum()
    in_target = mdp.gaussian((target.norm(dim=-1) - radii).clamp_min(0), 2 * radii)
    return ((7 * in_target + (1 + upright) / 2) / 8).float()


UPRIGHT = EnvConfig(
    num_envs=4096,
    dt=0.04,
    scene=build_scene,
    devices={"motors": MotorDriver},
    actions=Action(mdp.raw_action, device="motors", clip=1.0),
    observations={"policy": [Observation(observation, pure=True)], "critic": [Observation(observation, pure=True)]},
    components={"joints": Use(mdp.SampleJointState, positions=_positions)},
    rewards={"task": Reward(reward, weight=1 / 0.04)},
    terminations={"timeout": Termination.after_steps(1000)},
    resets={"joints": Reset(mdp.SampleJointState.sample)},
    reset_kinematics=False,
    skip_empty_reset=True,
    graph_terms=True,  # its observation and reward replay as CUDA graphs on an eager step
)
SWIM = replace(
    UPRIGHT,
    scene=Build(build_scene, target=True),
    observations={
        "policy": [Observation(observation, pure=True, swim=True)],
        "critic": [Observation(observation, pure=True, swim=True)],
    },
    components={
        "joints": Use(mdp.SampleJointState, positions=_positions, randomize=_target, targets=(("geom_pos", "target"),))
    },
    rewards={"task": Reward(reward, weight=1 / 0.04, swim=True)},
)
