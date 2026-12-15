"""Turn a cube around a vertical axis in a palm-up Allegro Hand."""

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Optional, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import trimesh
import warp as wp

from robokit import mdp
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination, Use
from robokit.sim import RenderConfig, SimDriver, mjcf_scene


JOINTS = tuple(f"joint_{i}.0" for i in range(16))
"""The hand's joints, finger by finger."""
PADS = (
    "base_link", "link_0.0", "link_4.0", "link_8.0", "link_14.0", "link_15.0", "link_15.0_tip",
    "link_1.0", "link_2.0", "link_3.0_tip", "link_5.0", "link_6.0", "link_7.0_tip",
    "link_9.0", "link_10.0", "link_11.0_tip",
)  # fmt: skip
"""The bodies with touch sensors, in sensor order."""


def build_scene(*, varied: bool = False, objects: Optional[Tuple[str, ...]] = None) -> Scene:
    """The palm-up hand below a free object (YCB's `objects` in turn), with touch; numeric `allegro_rotate/heights`."""
    from robokit.assets.robots.end_effectors.allegro_hand import URDF_PATH_RIGHT

    hand = mujoco.MjSpec.from_file(str(URDF_PATH_RIGHT))
    hand.compiler.balanceinertia = True
    hand.compiler.fusestatic = False
    for mesh in hand.meshes:
        mesh.file = str(URDF_PATH_RIGHT.parent / mesh.file)
    for body in hand.bodies[1:]:
        body.gravcomp = 1
    s = math.sqrt(0.5)
    spec = mjcf_scene.build_scene_spec([(hand, (0, 0, 0.25, -s, 0, s, 0))], timestep=0.01)
    for name in JOINTS:
        actuator = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        actuator.set_to_position(kp=400, kv=10)
        actuator.forcerange = (-50, 50)
        spec.joint(name).armature = 0.04  # kp dt^2: MuJoCo's explicit stiffness stays stable
    for finger in ("link_0.0", "link_4.0", "link_8.0", "link_12.0"):  # each overlaps the fixed palm, its parent
        spec.add_exclude(bodyname1="base_link", bodyname2=finger)
    for body_name in PADS:
        body = spec.body(body_name)
        size = (0.045, 0.052, 0.02) if body_name == "base_link" else (0.024, 0.024, 0.029)
        body.add_site(name=f"touch_{body_name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, group=5)
        spec.add_sensor(
            name=f"touch_{body_name}", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"touch_{body_name}",
        )  # fmt: skip
    rng = np.random.default_rng(0)
    half = float(0.04 * max(0.5, rng.normal(1, 0.1))) if varied else 0.04
    cube = spec.worldbody.add_body(name="cube", pos=(0, 0, 0.28))
    cube.add_freejoint(name="cube")
    spec.worldbody.add_camera(name="policy", pos=(0.15, 0, 0.45), xyaxes=(0, 1, 0, -0.2, 0, 0.25), fovy=90)
    heights = [0.25 + (half if varied else 0.03)]
    if objects is None:
        cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=(half, half, half), rgba=(0.92, 0.9, 0.8, 1))
        spec.add_numeric(name="allegro_rotate/heights", data=heights)
        model = mjcf_scene.compile_with_lighting(spec)
    else:
        from robokit.assets.datasets import ycb

        for finger in range(0, 16, 4):
            spec.add_exclude(bodyname1="base_link", bodyname2=f"link_{finger}.0")
        names = objects or ycb.MODELS
        with ThreadPoolExecutor(max_workers=8) as loaders:
            files = tuple(loaders.map(ycb.model_path, names))
        specs, heights = [], []
        for name, path in zip(names, files):
            variant = spec.copy()
            raw = trimesh.load_mesh(path, skip_materials=True, process=False)
            scale, density = ycb.MASS_SETTINGS.get(name, (1.0, 1000))
            center = raw.bounds.mean(axis=0) * scale
            variant.add_mesh(name="prop", file=str(path), scale=(scale,) * 3)
            variant.body("cube").add_geom(
                name="cube",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="prop",
                pos=-center,
                density=density,
                friction=(0.3, 0.005, 0.0001),
                rgba=(0.78, 0.68, 0.46, 1),
            )
            specs.append(variant)
            heights.append(0.25 + 0.5 * float(raw.extents[2]) * scale)
        for variant in specs:
            variant.add_numeric(name="allegro_rotate/heights", data=heights)
        model = mjcf_scene.compile_with_lighting(specs[0]) if len(specs) == 1 else specs
    return Scene(model, cpu_state=True, step_refresh=True, njmax=224 if objects is None else 464)


def _positions(env: Env, q: torch.Tensor, rng: Optional[torch.Generator]) -> torch.Tensor:
    """Drop the cube near its start above the open hand."""
    rotation = env.component(Rotation)
    center = q[:, rotation.cube][:, :3].normal_(std=0.02, generator=rng)
    center[:, 2].abs_().add_(rotation.object_heights[0])
    q[:, rotation.q_adr] = 0.0
    return q


def dropped(env: Env) -> torch.Tensor:
    """The cube is below the hand's grip."""
    return env.sim.data.torch.qpos[:, int(env.sim.mjm.joint("cube").qposadr[0]) + 2] < 0.2


class Rotation(Component):
    """Accumulate object turning in the chosen plane and score the motion; the hand's and object's coordinates."""

    def __init__(self, env: Env, random_axis: bool = False):
        model, q = env.sim.mjm, env.sim.data.torch.qpos
        self.random_axis = random_axis
        self.axis = q.new_tensor((0.0, 0.0, 1.0)).expand(env.num_envs, 3).clone()
        self.tangent = self.axis.roll(1, dims=1)
        self.direction = self.tangent.clone()
        k = len(model.numeric("allegro_rotate/heights").data)  # the objects, their worlds as `Scene` splits them
        counts = np.bincount(np.arange(env.num_envs) % k, minlength=k)
        self.objects = torch.as_tensor(np.repeat(np.arange(k), counts), device=q.device, dtype=torch.int32)
        """Each world's object."""
        self.total = q.new_zeros(env.num_envs)
        self.increment = q.new_zeros(env.num_envs)
        self.q_adr = torch.tensor([int(model.joint(name).qposadr[0]) for name in JOINTS], device=q.device)
        self.qd_adr = torch.tensor([int(model.joint(name).dofadr[0]) for name in JOINTS], device=q.device)
        self.state_q_adr = self.q_adr.reshape(4, 4).T.reshape(-1)
        self.state_qd_adr = self.qd_adr.reshape(4, 4).T.reshape(-1)
        cube, rate = int(model.joint("cube").qposadr[0]), int(model.joint("cube").dofadr[0])
        self.cube, self.cube_rate = slice(cube, cube + 7), slice(rate, rate + 3)
        """The object's pose in `qpos` and its linear velocity in `qvel`."""
        self.palm, self.object_body = model.body("palm").id, model.body("cube").id
        self.tips = torch.tensor([model.body(f"link_{i}.0_tip").id for i in (15, 3, 7, 11)], device=q.device)
        start = int(model.sensor(f"touch_{PADS[0]}").adr[0])
        self.touch = slice(start, start + len(PADS))
        self.object_heights = q.new_tensor(model.numeric("allegro_rotate/heights").data)
        """Each object's start height."""

    def reset(self, mask: torch.Tensor):
        if self.random_axis:
            choices = torch.randint(3, (len(mask),), device=mask.device)
            axes = torch.nn.functional.one_hot(choices, 3).to(self.axis.dtype)
            self.axis.copy_(torch.where(mask[:, None], axes, self.axis))
            self.tangent.copy_(self.axis.roll(1, dims=1))
        self.direction.copy_(torch.where(mask[:, None], self.tangent, self.direction))
        self.total.masked_fill_(mask, 0)
        self.increment.masked_fill_(mask, 0)

    def sample(self, env: Env, mask: torch.Tensor):
        """Randomize the object state and pick a fresh shape for a one-world catalogue."""
        data = env.sim.data.torch
        selected = wp.from_torch(mask)
        if env.num_envs == 1 and len(self.object_heights) > 1:
            index = torch.randint(len(self.object_heights), (1,), dtype=torch.int32, device=mask.device)
            self.objects.copy_(torch.where(mask, index, self.objects))
            env.sim.set_scene(selected, wp.from_torch(self.objects))
        env.sim.reset(selected)
        q = data.qpos[:, self.cube]
        pos = q.new_empty((env.num_envs, 3)).normal_(std=0.02)
        pos[:, 2].abs_().add_(self.object_heights[self.objects.long()])
        q[:, :3].copy_(torch.where(mask[:, None], pos, q[:, :3]))

    def position_target(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """Move each position target by at most 0.1 radians from the measured angle."""
        return env.sim.data.torch.qpos[:, self.q_adr] + 0.1 * action

    def observe(self, env: Env, privileged: bool = True) -> torch.Tensor:
        """Read hand proprioception and target axis, plus the object state when requested."""
        data = env.sim.data.torch
        T_world_cube = data.qpos[:, self.cube]
        palm, tips = self.palm, self.tips
        T_world_tips = torch.cat([data.xpos[:, tips], data.xquat[:, tips]], dim=2)
        fields = (
            data.qpos[:, self.state_q_adr], data.qvel[:, self.state_qd_adr], data.xpos[:, palm],
            data.xquat[:, palm], T_world_tips, 0.01 * data.sensordata[:, self.touch], self.axis,
        )  # fmt: skip
        if privileged:
            fields += (T_world_cube, data.xpos[:, tips] - T_world_cube[:, None, :3])
        return mdp.pack_observation(env.num_envs, *fields)

    def step(self, env: Env):
        matrix = env.sim.data.torch.xmat[:, self.object_body].reshape(env.num_envs, 3, 3)
        rotated = (matrix @ self.tangent[..., None]).squeeze(-1)
        projected = rotated - (rotated * self.axis).sum(1, keepdim=True) * self.axis
        next_dir = projected / projected.norm(dim=1, keepdim=True).clamp_min(1e-8)
        cos_turn = (next_dir * self.direction).sum(1).clamp(0, 1)
        self.increment.copy_(cos_turn.acos().clamp_max(math.pi / 20))
        self.direction.copy_(next_dir)
        self.total.add_(self.increment)

    def reward(self, env: Env) -> torch.Tensor:
        data = env.sim.data.torch
        qd = data.qvel[:, self.qd_adr]
        torque = data.qfrc_actuator[:, self.qd_adr]
        power = (torque * qd).sum(1).abs()
        speed = data.qvel[:, self.cube_rate].norm(dim=1)
        cube = data.qpos[:, self.cube][:, :3]
        distance = (data.xpos[:, self.tips] - cube[:, None]).norm(dim=2)
        grasp = (0.1 / (0.02 + 4 * distance)).clamp_max(1).mean(1)
        return ((20 * self.increment + grasp - 0.1 * speed - 50 * dropped(env)
                 - 0.0003 * (power + torque.norm(dim=1))) / 4).float()  # fmt: skip


def success(env: Env) -> torch.Tensor:
    """Turn the cube through two revolutions without dropping it."""
    return (env.component(Rotation).total > 4 * math.pi) & ~dropped(env)


LEVEL0 = EnvConfig(
    num_envs=4096,
    dt=0.05,
    scene=build_scene,
    devices={"hand": SimDriver},
    actions=Action(Rotation.position_target, device="hand", clip=1),
    observations={
        "policy": [Observation(Rotation.observe, pure=True)],
        "critic": [Observation(Rotation.observe, pure=True)],
    },
    rewards={"rotation": Reward(Rotation.reward, weight=20)},
    terminations={
        "timeout": Termination.after_steps(300),
        "dropped": Termination(dropped),
        "success": Termination(success),
    },
    components={"joints": Use(mdp.SampleJointState, positions=_positions), "rotation": Rotation},
    resets={"joint_state": Reset(mdp.SampleJointState.sample)},
    skip_empty_reset=True,
)
LEVEL1 = replace(LEVEL0, scene=Build(build_scene, varied=True))
LEVEL0_RGB = replace(
    LEVEL0,
    cameras={"camera": RenderConfig("policy")},
    observations={"policy": [Observation(mdp.rgb)], "critic": [Observation(Rotation.observe, pure=True)]},
)
LEVEL1_RGB = replace(LEVEL0_RGB, scene=Build(build_scene, varied=True))

# Rotate any of the 78 YCB objects about the vertical or a random coordinate axis.
LEVEL2 = replace(
    LEVEL0,
    scene=Build(build_scene, objects=()),
    components={"rotation": Rotation},
    resets={"objects": Reset(Rotation.sample)},
)
LEVEL3 = replace(LEVEL2, components={"rotation": Use(Rotation, random_axis=True)})
LEVEL2_RGB = replace(
    LEVEL2,
    cameras={"camera": RenderConfig("policy")},
    observations={
        "policy": [Observation(Rotation.observe, pure=True, privileged=False)],
        "critic": [Observation(Rotation.observe, pure=True)],
        "rgb": [Observation(mdp.rgb)],
    },
)
LEVEL3_RGB = replace(LEVEL2_RGB, components=LEVEL3.components)
