"""NIST assembly: an arm puts AssembleNIST's six NIST board parts in place, training on cheaper physics."""

import copy
import xml.etree.ElementTree as ET
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit import mdp
from robokit.assets.datasets import nist_assembly
from robokit.env import Action, Build, Component, Env, EnvConfig, Observation, Reset, Reward, Scene, Termination
from robokit.sim import SceneConfig, Sim, SimDriver
from robokit.xform.utils import quaternion_to_matrix


DT = 0.04  # s per action
PHYSICS = SceneConfig(
    # only the part, fixture, obstacles within 8 cm, board, table, hand and fingers collide
    collide=r"(\w+_)?(part\d+|fix\d+|obst_near_\w+)|board|table|hand|(left|right)_finger",
    condim=3,
    condim_geoms="(left|right)_finger",
    min_timeconst=0.005,  # the gears' stiff contacts back to the others'
    min_impedance_width=0.0005,
    timestep=0.0025,
    cone=mujoco.mjtCone.mjCONE_PYRAMIDAL,
    impratio=1.0,
    iterations=4,
    ls_iterations=4,
)
"""Training's physics (see `SceneConfig.apply`); the evaluation runs the scenes' own, `SceneConfig()`."""
# the arm's PD gains, torque limits (N m) and speed limits (rad/s), for the control cost and the safety check
LIMITS = ((600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0), (50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0),
          (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0), (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61))  # fmt: skip


def _setup(sim: Sim) -> None:
    """Cap the solver at `nist/iterations` for speed, but not on CPU MuJoCo, whose Newton then spins the part away."""
    if sim.physics != "mujoco":
        sim.opt.iterations, sim.opt.ls_iterations = (int(n) for n in sim.mjm.numeric("nist/iterations").data)


def build_scene(
    physics: SceneConfig = PHYSICS,
    njmax: int = 912,
    nconmax: int = 96,
    task_names: Optional[Sequence[str]] = None,
    movable_fixture: bool = False,
    wrist_force: bool = False,
    gear: bool = False,
) -> Scene:
    """Every task's scene, a world taking a task's rows each reset; MJCF text `nist/tasks` names them.

    Args:
        physics: The physics (see `SceneConfig.apply`); CPU MuJoCo keeps the scenes' own solver iterations.
        njmax: Constraint rows per world, 2048 in evaluation.
        nconmax: Contacts per world, 512 in evaluation.
        task_names: The task scenes to load, in the order used by the reset bank.
        movable_fixture: Make the fixtures movable by a mocap pose.
        wrist_force: Measure force at the wrist and refresh the final wrist state.
        gear: Only the medium gear and the mounted flanking gears, with a movable fixture and finer physics.
    """
    if gear:
        task_names, njmax, nconmax, movable_fixture = ("Gm",), 1792, 160, True
        physics = replace(PHYSICS, collide=PHYSICS.collide.replace(r"fix\d+", r"fix(?:_gear)?\d+"), timestep=1 / 480)
    data = nist_assembly.DIR
    tasks = np.load(data / "tables.npz")["tasks"].tolist() if task_names is None else list(task_names)

    # --- scene: every scene at a 0.5 ms timestep ---
    roots = []  # one scene with every task's geoms, then one per task, whose rows a world takes on reset
    task_geoms = {"fix": ".//body[@name='fixture']", "part": ".//body[@name='part']", "obst": "worldbody"}
    for task in tasks:
        root = ET.fromstring((data / f"{task}.xml").read_text())
        root.find("compiler").set("meshdir", str(data / "assets"))
        meshes = {mesh.get("name"): mesh for mesh in root.find("asset").findall("mesh") if mesh.get("name")}
        # the task's geoms and meshes get its name, and join the first scene
        for prefix, path in task_geoms.items():
            for geom in root.find(path).findall("geom"):
                if not geom.get("name", "").startswith(prefix):  # the table and board are in every scene
                    continue
                mesh = meshes.get(geom.get("mesh"))
                geom.set("name", f"{task}_{geom.get('name')}")
                if prefix != "obst" and mesh is not None:  # obstacle meshes are named by asset already
                    mesh.attrib["name"] = f"{task}_{mesh.attrib['name']}"
                    geom.attrib["mesh"] = mesh.attrib["name"]
                if roots:
                    roots[0].find(path).append(copy.deepcopy(geom))
                    if mesh is not None and roots[0].find(f"asset/mesh[@name='{mesh.get('name')}']") is None:
                        roots[0].find("asset").append(copy.deepcopy(mesh))
        sensor = ET.SubElement(root, "sensor")  # the arm joints' positions, then velocities, after each substep
        for kind in ("jointpos", "jointvel"):
            for i in range(7):
                ET.SubElement(sensor, kind, joint=f"joint{i + 1}")
        fixture_element = root.find(task_geoms["fix"])
        assert fixture_element is not None
        if wrist_force:
            ET.SubElement(sensor, "force", name="robot/wrist_force", site="tcp")
            ET.SubElement(fixture_element, "site", name="gear_entrance", pos="0.02025 0 0.025")
        if movable_fixture:
            fixture_element.set("mocap", "true")
        if not roots and len(tasks) > 1:  # the first task's scene also starts the scene with every task's geoms
            roots.append(copy.deepcopy(root))
        roots.append(root)
    specs = [mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode")) for root in roots]
    for spec in specs:
        spec.add_text(name="nist/tasks", data=" ".join(tasks))
        own = spec.option  # the scene's solver iterations stay, `_setup` caps them past CPU MuJoCo
        spec.add_numeric(
            name="nist/iterations",
            data=[physics.iterations or own.iterations, physics.ls_iterations or own.ls_iterations],
        )
    specs = [replace(physics, iterations=0, ls_iterations=0).apply(spec) for spec in specs]
    model = specs[0] if len(tasks) == 1 else specs  # worlds in turn, each taking its task's rows at reset
    return Scene(model, setup=_setup, torch_stream=True, njmax=njmax, nconmax=nconmax, step_refresh=wrist_force)


class Target(Component):
    """The arm's joint targets (its joints + `scale` x the action) and the gripper's, latched by the action past +-0.5.

    Args:
        scale: Each arm joint's offset at action 1, rad.
        grip: The gripper's open and closed targets, m per finger.
    """

    def __init__(
        self,
        env: Env,
        scale: Sequence[float] = (0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17),
        grip: Tuple[float, float] = (0.04, -0.01),
    ):
        mjm, n, dev = env.sim.mjm, env.num_envs, env.device
        joints = [mjm.joint(f"joint{i + 1}") for i in range(7)]
        self.env, self.grip, self.joints = env, grip, [joint.id for joint in joints]
        self.q_adr = torch.tensor([joint.qposadr[0] for joint in joints], device=dev)
        self.v_adr = torch.tensor([joint.dofadr[0] for joint in joints], device=dev)
        self.finger_q = torch.tensor([mjm.joint(f"finger_joint{i + 1}").qposadr[0] for i in range(2)], device=dev)
        self.lo, self.hi = torch.tensor(np.array([joint.range for joint in joints]).T, device=dev, dtype=torch.float32)
        self.scale, self.limits = torch.tensor(scale, device=dev), torch.tensor(LIMITS, device=dev)
        self.qpos0 = wp.to_torch(env.sim.model.qpos0)  # each world's task pose, restored on divergence
        self.arm, self.torque = torch.zeros(n, 7, device=dev), torch.zeros(n, 7, device=dev)  # torque: substeps' mean
        self.gripper = torch.zeros(n, device=dev)
        self.diverged = self.unsafe = torch.zeros(n, dtype=torch.bool, device=dev)
        self.cost = torch.zeros(n, device=dev)

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """The action's targets: the arm's joints, then the gripper's."""
        self.arm = (env.sim.data.torch.qpos[:, self.q_adr] + self.scale * action[:, :7]).clamp(self.lo, self.hi)
        gripper = torch.where(action[:, 7] < -0.5, self.grip[1], self.gripper)  # |action| <= 0.5 keeps it
        self.gripper = torch.where(action[:, 7] > 0.5, self.grip[0], gripper)
        return torch.cat([self.arm, self.gripper[:, None]], 1)

    def control_cost(self, env: Env) -> torch.Tensor:
        """The step's control cost."""
        return self.cost

    def is_unsafe(self, env: Env) -> torch.Tensor:
        """A safety failure this step: an arm joint over its speed limit, or diverged physics."""
        return self.unsafe

    def step(self, env: Env):
        """The arm's substep joints, torques and safety; diverged worlds (NaN or past 1e10) back to their pose."""
        data = env.sim.data.torch
        # the arm joints after each substep: the sensors after substep k hold the state after substep k - 1
        sensors = data.substep_sensordata
        joint_pos = torch.cat([sensors[1:, :, :7].transpose(0, 1), data.qpos[:, None, self.q_adr]], 1)
        joint_vel = torch.cat([sensors[1:, :, 7:].transpose(0, 1), data.qvel[:, None, self.v_adr]], 1)
        self.diverged = ~(torch.cat([data.qpos, data.qvel], 1).abs() < 1e10).all(1)
        data.qpos.copy_(torch.where(self.diverged[:, None], self.qpos0, data.qpos))
        data.qvel.masked_fill_(self.diverged[:, None], 0.0)
        env.sim.kinematics()
        kp, kd, torque_limit, speed_limit = self.limits
        torque = (kp * (self.arm[:, None] - joint_pos) - kd * joint_vel).clamp(-torque_limit, torque_limit).mean(1)
        self.torque = torch.where(self.diverged[:, None], 0.0, torque)  # the substeps' mean
        self.unsafe = (joint_vel.abs() > speed_limit).any(2).any(1) | self.diverged  # a joint over its speed limit
        # the cost: 2e-5 x (the action's squared norm + the joint speeds and mean torques over their limits, squared)
        speed = data.qvel[:, self.v_adr]
        self.cost = 2e-5 * (
            (env.action**2).sum(1) + ((speed / speed_limit) ** 2).sum(1) + ((self.torque / torque_limit) ** 2).sum(1)
        )

    def reset(self, mask: torch.Tensor):
        is_open = self.env.sim.data.torch.qpos[:, self.finger_q].mean(1) > 0.036  # closed unless open
        self.gripper = torch.where(mask, torch.where(is_open, self.grip[0], self.grip[1]), self.gripper)


class Bank(Component):
    """The tasks' tables and each reset world from a reset-bank entry: `entries`', or one Success Guided Sampling draws.

    Args:
        entries: Each world's entry, at every reset; None: drawn.
        states: The reset bank's states, AssembleNIST's rows; None: the training banks' first 640 entries per family.
        task_of: Each state's task.
        reset_family: The training banks' family; None: every family.
    """

    def __init__(
        self,
        env: Env,
        entries: Optional[np.ndarray] = None,
        states: Optional[np.ndarray] = None,
        task_of: Optional[np.ndarray] = None,
        reset_family: Optional[int] = None,
    ):
        mjm, data, n, dev = env.sim.mjm, nist_assembly.DIR, env.num_envs, env.device
        tasks = env.sim.text("nist/tasks").split()
        self.tasks: List[str] = tasks
        """The tasks' names, as the scene's MJCF names them."""
        tables = np.load(data / "tables.npz")
        selected = [tables["tasks"].tolist().index(task) for task in tasks]
        if states is None:  # the training banks: the first 640 entries of each task's reset family
            banks = [np.load(data / "banks" / f"{task}_train.npz") for task in tasks]
            keep = [
                np.concatenate(
                    [
                        np.flatnonzero(b["family"] == f)[:640]
                        for f in (np.unique(b["family"]) if reset_family is None else (reset_family,))
                    ]
                )
                for b in banks
            ]
            states = np.concatenate([b["states"][np.sort(k)] for b, k in zip(banks, keep)])
            task_of = np.concatenate([np.full(len(k), i) for i, k in enumerate(keep)])
        self.states = torch.tensor(states[:, 1 : 1 + mjm.nq + mjm.nv], dtype=torch.float32, device=dev)
        """The reset bank: each entry's qpos, then qvel."""
        self.entry_task = torch.as_tensor(task_of, device=dev)
        """Each bank entry's task."""
        self.keypoints = torch.tensor(tables["keypoints"][selected], device=dev)
        """Each task's success keypoints in the part's frame."""
        goals = torch.tensor(tables["keypoint_goals"][selected], device=dev)
        fixture = mjm.body("fixture")
        self.fixture = int(fixture.mocapid[0])
        """The moving fixture's mocap index, or -1 for a fixed fixture."""
        if self.fixture >= 0:
            R_world_fixture = quaternion_to_matrix(torch.tensor(fixture.quat, device=dev).float()[None])[0]
            goals = (goals - torch.tensor(fixture.pos, device=dev).to(goals)) @ R_world_fixture.to(goals)
        self.keypoint_goals = goals
        """Each task's keypoints, assembled (in the fixture's frame if it moves)."""
        self.points: Dict[str, torch.Tensor] = {
            k: torch.tensor(v[selected] if v.ndim == 3 else v, device=dev)
            for k, v in tables.items()
            if k.endswith("_points")
        }
        """What `Net` places, by `tables.npz`'s `*_points` names."""
        size = len(self.states)
        self.entries = None if entries is None else torch.as_tensor(entries, device=dev)
        self.outcomes = np.zeros((size, 50), dtype=np.uint8)  # each entry's last 50 episodes' successes
        self.visits = np.zeros(size, dtype=np.int64)
        self.cdf = torch.arange(1, size + 1, dtype=torch.float64, device=dev) / size  # uniform until weighed
        self.log = []  # (entry, success, ended) per reset since the last `success_guided`
        self.entry, self.task = (
            torch.zeros(n, dtype=torch.long, device=dev),
            torch.zeros(n, dtype=torch.long, device=dev),
        )
        self.episodes, self.success_rate = 0, 0.0  # the episodes ended before the last `success_guided`, their success
        self.part_q = int(env.sim.mjm.joint("part_free").qposadr[0])
        self.succeeded = torch.zeros(n, dtype=torch.bool, device=dev)
        """Every keypoint of the part within 1 mm of its assembled place, without a safety failure."""

    def sample(self, env: Env, mask: torch.Tensor):
        """Reset the worlds `mask` marks, each from its entry."""
        data, n = env.sim.data.torch, env.num_envs
        entry = self.entries
        if entry is None:
            draw = torch.rand(n, dtype=torch.float64, device=env.device)
            entry = torch.searchsorted(self.cdf, draw).clamp(max=len(self.cdf) - 1)
        ended = mask & (env.steps > 0)  # episodes that ran
        self.log.append(torch.stack([self.entry, self.succeeded.long(), ended.long()]))
        self.entry = torch.where(mask, entry, self.entry)
        self.task = self.entry_task[self.entry]
        # the task's model rows (scene 0 has every task's geoms); `reset` then places its static geoms
        if len(self.tasks) > 1:
            env.sim.set_scene(wp.from_torch(mask), wp.from_torch((self.task + 1).int()))
        env.sim.reset(wp.from_torch(mask))
        nq, state = data.qpos.shape[1], self.states[self.entry]
        data.qpos.copy_(torch.where(mask[:, None], state[:, :nq], data.qpos))
        data.qvel.copy_(torch.where(mask[:, None], state[:, nq:], data.qvel))

    def is_assembled(self, env: Env) -> torch.Tensor:
        """The part assembled this step without a safety failure (`succeeded`)."""
        return self.succeeded

    def distance(self, env: Env) -> torch.Tensor:
        """Measure the farthest part keypoint from its corresponding seated position."""
        part = env.sim.data.torch.qpos[:, self.part_q : self.part_q + 7]
        keypoints = part[:, None, :3] + self.keypoints[self.task] @ quaternion_to_matrix(part[:, 3:]).transpose(1, 2)
        goals, fixture = self.keypoint_goals[self.task], self.fixture
        if fixture >= 0:
            data = env.sim.data.torch
            rotation = quaternion_to_matrix(data.mocap_quat[:, fixture].contiguous()).to(goals)
            goals = data.mocap_pos[:, fixture, None, :] + goals @ rotation.transpose(1, 2)
        return (keypoints - goals).norm(dim=2).max(1).values

    def step(self, env: Env):
        self.succeeded = (self.distance(env) < 0.001) & ~env.component(Target).unsafe

    @staticmethod
    def success_guided(env: Env, step: int):
        """A curriculum: record the episodes ended since the last call; weight entries 1e-4 + sqrt(p (1 - p))."""
        bank = env.component(Bank)
        if bank.log:
            entries, outcomes, ended = torch.cat(bank.log, 1).cpu().numpy()  # the one host sync, once per update
            done = ended > 0
            for entry, outcome in zip(entries[done], outcomes[done]):  # in order: an entry may end several episodes
                bank.outcomes[entry, bank.visits[entry] % 50] = outcome
                bank.visits[entry] += 1
            bank.episodes = int(ended.sum())
            bank.success_rate = float(outcomes[done].mean()) if done.any() else 0.0
            bank.log.clear()
        success = bank.outcomes.sum(1) / np.clip(bank.visits, 1, 50)
        weights = 1e-4 + np.sqrt(success * (1 - success))
        bank.cdf.copy_(torch.as_tensor(np.cumsum(weights) / weights.sum()))


class Proprio(Component):
    """The compact observation `Net` turns into point clouds: task, tcp pose, part pose, fingers, proprio frames.

    Args:
        history: The proprio frames observed, each the tcp's position, quaternion and twist, the joints, the action.
    """

    def __init__(self, env: Env, target: Target, bank: Bank, history: int = 5):
        mjm = env.sim.mjm
        self.env, self.target, self.bank = env, target, bank
        self.hand, self.tcp = mjm.body("hand").id, mjm.site("tcp").id
        self.part_q = int(mjm.joint("part_free").qposadr[0])
        self.split = (1, 3, 9, 12, 2, history * 30)  # `Net`'s
        self.hist = torch.zeros(env.num_envs, history, 30, device=env.device)

    def observe(self, env: Env) -> torch.Tensor:
        """The observation."""
        data, finger_q = env.sim.data.torch, self.target.finger_q
        part = data.qpos[:, self.part_q : self.part_q + 7]
        return torch.cat([self.bank.task[:, None], data.site_xpos[:, self.tcp],
                          quaternion_to_matrix(data.site_xquat[:, self.tcp]).flatten(1), part[:, :3],
                          quaternion_to_matrix(part[:, 3:]).flatten(1), data.qpos[:, finger_q], self.hist.flatten(1)],
                         1)  # fmt: skip

    def step(self, env: Env):
        self.hist = torch.cat([self.hist[:, 1:], self.frame()[:, None]], 1)

    def reset(self, mask: torch.Tensor):
        self.hist = torch.where(mask[:, None, None], self.frame()[:, None], self.hist)

    def frame(self) -> torch.Tensor:
        """This step's proprio frame."""
        env, target = self.env, self.target
        data = env.sim.data.torch
        joint_vel = data.qvel[:, target.v_adr]
        tcp, axis, anchor = data.site_xpos[:, self.tcp], data.xaxis[:, target.joints], data.xanchor[:, target.joints]
        tcp_lin_vel = (joint_vel[..., None] * torch.linalg.cross(axis, tcp[:, None] - anchor)).sum(1)
        tcp_ang_vel = (axis * joint_vel[..., None]).sum(1)
        q_wxyz_world_hand = data.xquat[:, self.hand]
        q_wxyz_world_hand = q_wxyz_world_hand * torch.where(q_wxyz_world_hand[:, 1:2] < 0, -1.0, 1.0)  # x >= 0
        joints = [data.qpos[:, target.q_adr], data.qpos[:, target.finger_q]]
        return torch.cat([tcp, q_wxyz_world_hand, tcp_lin_vel, tcp_ang_vel, *joints, env.action], 1)


NIST_ASSEMBLY = EnvConfig(
    num_envs=8192,
    dt=DT,
    scene=build_scene,
    devices={"robot": SimDriver},  # the arm's joints, then the gripper's tendon
    actions=Action(Target.targets, device="robot"),
    observations={"policy": [Observation(Proprio.observe)], "critic": [Observation(Proprio.observe)]},
    components={"action": Target, "policy/0": Proprio, "critic/0": Proprio, "bank": Bank},  # a Proprio per group
    rewards={  # AssembleNIST's, per step
        "success": Reward(Bank.is_assembled, weight=1.0 / DT),
        "cost": Reward(Target.control_cost, weight=-1.0 / DT),
        "safety": Reward(Target.is_unsafe, weight=0.0),  # logged only
    },
    terminations={  # assembled, or a safety failure (an arm joint over its speed limit, or diverged physics)
        "success": Termination(Bank.is_assembled),
        "unsafe": Termination(Target.is_unsafe),
        "timeout": Termination(mdp.time_out, time_out=True, steps=375),  # 15 s
    },
    resets={"bank": Reset(Bank.sample)},
    curriculum=Bank.success_guided,
)
"""The six tasks on training's physics, from the training banks' first 640 entries per reset family."""


NIST_GEAR_MESH = replace(
    NIST_ASSEMBLY,
    dt=1 / 15,
    scene=Build(build_scene, gear=True),
    rewards={
        "success": Reward(Bank.is_assembled, weight=15.0),
        "cost": Reward(Target.control_cost, weight=-15.0),
        "safety": NIST_ASSEMBLY.rewards["safety"],
    },
    terminations={**NIST_ASSEMBLY.terminations, "timeout": Termination.after_steps(300)},
)
"""Seat the Panda's medium gear between the two mounted flanking gears."""


__all__ = ["NIST_ASSEMBLY", "NIST_GEAR_MESH", "PHYSICS", "Bank", "Proprio", "Target", "build_scene"]
