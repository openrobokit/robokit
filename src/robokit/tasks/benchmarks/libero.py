"""LIBERO's tasks from their native exports: a Panda's joint targets at 20 Hz, LIBERO's controller and BDDL goal.

Example:
    fetch("libero_goal-0")  # `robokit.assets.libero.fetch`: the task GOAL runs, downloaded once
    env = Env(GOAL)  # one CPU world: LIBERO's physics and pixels, bit for bit, on the MuJoCo the export records
    fast = Env(replace(GOAL, physics=MjWarpConfig(legacy_boxes=True), renderer="mujoco", num_envs=2048))  # close
    obs, info = env.reset(seed=int(env.component(Seeds).resets["seed"][0]))
    obs, reward, terminated, truncated, info = env.step(obs["policy"])  # hold the joints a step
"""

import json
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp

from robokit import mdp
from robokit.assets.libero import ROOT
from robokit.env import Action, Component, Env, EnvConfig, Observation, Reset, Scene, Termination
from robokit.sim import MujocoConfig, RenderConfig, SimDriver


STATE = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "mocap_pos", "mocap_quat", "eq_active")
"""The data fields an export holds for each seed."""
CAMERAS = {
    name: RenderConfig(
        name, (800, 512), depth=True, options={"gl": {"hidden": (0,)}}
    )  # robosuite hides collision geoms
    for name in ("agentview", "robot0_eye_in_hand")
}
"""LIBERO's two cameras, as its matched evaluation draws them."""


class Seeds(Component):
    """Each world's row of the export; `start` resets worlds to their seeds' native resets."""

    def __init__(self, env: Env):
        self.path = Path(env.sim.text("mjcf")).parent
        """The export: the folder of the scene's MJCF."""
        self.task: Dict[str, Any] = json.loads((self.path / "task.json").read_text())
        """The export's `task.json`: the controller's constants, the cameras, the goal and the step limit."""
        if self.task.get("mjcf") != "complete":
            raise ValueError(f"{self.path} is an older export: delete it, `robokit.assets.libero.fetch` downloads it")
        pin, mjm = self.task["mujoco"], env.sim.mjm
        if isinstance(env.config.physics, MujocoConfig) and mujoco.__version__ != pin:
            warnings.warn(
                f"{self.path} is LIBERO on MuJoCo {pin}, not {mujoco.__version__}: physics and pixels differ slightly "
                f"from LIBERO's; `uv run --isolated --with mujoco=={pin} ...` runs them as LIBERO does",
                stacklevel=3,
            )
        if round(env.dt / mjm.opt.timestep) != env.config.sim_steps:
            raise ValueError(f"{env.dt} s is not sim_steps={env.config.sim_steps} of the {mjm.opt.timestep} s timestep")
        with np.load(self.path / "resets.npz") as saved:
            self.resets: Dict[str, np.ndarray] = {key: saved[key] for key in saved.files}
            """The export's `resets.npz`: each seed's native state, gripper and the model fields a seed moves."""
        resets, n = self.resets, env.num_envs
        if moved := {key[6:] for key in resets if key.startswith("index/")} & {"geom_pos", "geom_quat", "bvh_aabb"}:
            raise ValueError(f"{self.path}'s seeds move {sorted(moved)}, which this task does not reproduce")
        self.row = {int(seed): i for i, seed in enumerate(resets["seed"])}
        self.env_seeds, self.rows = resets["seed"], np.zeros(n, dtype=int)
        self.rng: Any = None  # the generator of the last seeded `Env.reset`
        self.fields = {  # (MuJoCo Warp keeps no site colours: it draws no sites)
            key[6:]: (resets[key], resets[f"model/{key[6:]}"])
            for key in resets
            if key.startswith("index/") and hasattr(env.sim.model, key[6:])
        }

    @property
    def seeds(self) -> np.ndarray:
        """Each world's seed."""
        return self.env_seeds[self.rows]

    def start(self, env: Env, mask: torch.Tensor):
        """Reset the worlds `mask` marks: `Env.reset(seed=s)` gives world w the w-th exported seed from s on."""
        sim, n = env.sim, env.num_envs
        if env.np_random is not self.rng:  # a seeded reset, from its seed; or the first, from the export's first
            seed = env.np_random_seed if self.rng is not None else int(self.resets["seed"][0])
            if seed not in self.row:
                raise ValueError(f"seed {seed} is not in {self.path}: export the task with it")
            self.rng, self.rows[:] = env.np_random, self.row[seed] + np.arange(n) - n
        worlds = np.flatnonzero(mask.cpu().numpy())
        self.rows[worlds] = rows = (self.rows[worlds] + n) % len(self.row)  # a later reset: `num_envs` seeds on
        index = torch.as_tensor(worlds)
        for key, (columns, values) in self.fields.items():  # the model fields a seed moves, a row per world
            out = wp.to_torch(getattr(sim.model, key))
            flat = out.view(out.shape[0], -1)
            flat[index[:, None], torch.as_tensor(columns)] = torch.as_tensor(values[rows], dtype=out.dtype).to(
                out.device
            )
        sim.reset(wp.from_torch(mask.contiguous()))  # fixed bodies follow the moved model
        data = sim.data.torch
        for key in STATE:
            out = getattr(data, key)
            if out.numel():
                out[index.to(out.device)] = torch.as_tensor(self.resets[key][rows], dtype=out.dtype).to(out.device)
        warm = data.qacc_warmstart.clone()  # `mj_forward` moves the warm start, which the next step's solver reads
        sim.forward()
        data.qacc_warmstart.copy_(warm)


class Controller(Component):
    """LIBERO's joint controller each physics step: impedance toward a goal at most `delta` ahead, and the gripper."""

    def __init__(self, env: Env, seeds: Seeds):
        task, sim, n = seeds.task, env.sim, env.num_envs
        data = sim.data.torch
        self.seeds, self.grippers = seeds, seeds.resets["gripper"]
        self.dtype, device = data.qpos.dtype, data.qpos.device
        self.arm, self.dofs = torch.tensor(task["qpos"][:7], device=device), torch.tensor(task["dof"], device=device)
        self.kp, self.kd, self.delta = (
            torch.tensor(task[k], dtype=self.dtype, device=device) for k in ("kp", "kd", "delta")
        )
        ranges = torch.tensor(sim.mjm.actuator_ctrlrange, dtype=self.dtype, device=device)
        self.low, self.high = ranges[task["arm"]].T
        fingers = ranges[task["fingers"]]
        self.bias, self.weight = 0.5 * (fingers[:, 1] + fingers[:, 0]), 0.5 * (fingers[:, 1] - fingers[:, 0])
        self.sides = torch.tensor([-1.0, 1.0], dtype=self.dtype, device=device) * task["gripper_speed"]
        self.goal = torch.zeros((n, 7), dtype=self.dtype, device=device)
        self.change = torch.zeros((n, 2), dtype=self.dtype, device=device)
        self.gripper = torch.zeros_like(self.change)
        self.native = self.dtype == torch.float64 and device.type == "cpu"  # MuJoCo's own MjData, in NumPy
        # LIBERO's MjData forwards as robosuite does (`targets`); other physics refresh after each step
        sim.step_refresh = not (isinstance(env.config.physics, MujocoConfig) and n == 1)
        mjm, dofs, rows = sim.mjm, task["dof"], {}
        self.legacy = "M_rowadr" not in dir(mjm)  # MuJoCo 3.3's inertia, `qM`: each dof's row runs up its ancestors
        for i in dofs:  # each arm dof's row of the sparse inertia: its columns' flat indices
            if self.legacy:
                j, at, rows[i] = i, int(mjm.dof_Madr[i]), {}
                while j >= 0:
                    rows[i][j], j, at = at, int(mjm.dof_parentid[j]), at + 1
            else:  # compressed rows, `M`
                at = int(mjm.M_rowadr[i])
                rows[i] = {int(j): at + k for k, j in enumerate(mjm.M_colind[at : at + mjm.M_rownnz[i]])}
        entry = [rows[max(i, j)][min(i, j)] for i in dofs for j in dofs]  # the lower triangle, mirrored
        self.entries = torch.tensor(entry, device=device).view(len(dofs), len(dofs))

    def targets(self, env: Env, action: torch.Tensor) -> torch.Tensor:
        """This physics step's controls, as robosuite computes them: the arm's torques, the fingers' positions."""
        sim = env.sim
        for _ in range(2 if self.native else 0):  # robosuite's step and controller forward (the warm start moves)
            sim.forward()  # (other physics refresh after each step)
        data = sim.data.torch
        q, v = data.qpos[:, self.arm], data.qvel[:, self.dofs]
        if env.sim_interval == 0:  # a policy step: its goal and gripper command
            target = action.to(self.dtype)
            one, delta = torch.ones_like(self.delta), self.delta
            i_lo, i_hi, o_lo, o_hi = -one, one, -delta, delta
            command = torch.clamp(i_lo + (target[:, :7] - q - o_lo) * (i_hi - i_lo) / (o_hi - o_lo), i_lo, i_hi)
            command = torch.clamp(command, i_lo, i_hi)  # robosuite's `scale_action`
            scale = torch.abs(o_hi - o_lo) / torch.abs(i_hi - i_lo)
            self.goal.copy_(q + ((command - (i_hi + i_lo) / 2.0) * scale + (o_hi + o_lo) / 2.0))
            opening = torch.clamp((target[:, 7] - target[:, 8] - 0.001) / (0.08 - 0.001), 0.0, 1.0)
            self.change.copy_(self.sides * torch.sign(1 - 2 * opening)[:, None])
        self.gripper.copy_(torch.clamp(self.gripper + self.change, -1.0, 1.0))
        accel = (self.goal - q) * self.kp + (-v) * self.kd
        inertia = data.qM if self.legacy else data.M
        if self.native:  # robosuite's NumPy: the arm's block of the dense matrix times the accelerations
            inertia, entries = inertia.numpy(), self.entries.numpy()
            blocks = [np.asfortranarray(m[entries]) for m in inertia]  # robosuite's block is column-major: BLAS's sums
            torque = torch.from_numpy(np.stack([np.dot(m, a) for m, a in zip(blocks, accel.numpy())]))
        else:
            torque = (inertia[:, self.entries] @ accel[..., None])[..., 0]
        torque = torch.clamp(torque + data.qfrc_bias[:, self.dofs], self.low, self.high)
        return torch.cat([torque, self.bias + self.weight * self.gripper], 1)

    def reset(self, mask: torch.Tensor):
        rows = self.seeds.rows[mask.cpu().numpy()]
        self.gripper[mask] = torch.as_tensor(self.grippers[rows], dtype=self.dtype).to(self.gripper.device)


class Goal(Component):
    """LIBERO's goal, its BDDL predicates as the export resolved them: on, in, open, close, turn on and turn off."""

    def __init__(self, env: Env, seeds: Seeds):
        sim, goals = env.sim, seeds.task["goals"]
        self.goals, self.native = goals, sim.data.torch.qpos.dtype == torch.float64
        labels = np.zeros((len(goals), sim.mjm.ngeom), dtype=np.int64)  # 1: the subject's geoms, 2: its support's
        for index, goal in enumerate(goals):
            for label, geoms in enumerate(goal.get("contact") or (), 1):
                labels[index, geoms] = label
        self.labels = torch.as_tensor(labels, device=sim.data.torch.qpos.device)

    def met(self, env: Env) -> torch.Tensor:
        """Whether every predicate holds, by the last physics step's contacts, poses and joints, as LIBERO reads."""
        sim, n = env.sim, env.num_envs
        data = sim.data.torch
        if self.native:  # the C engine's contact list
            touching = torch.zeros((n, len(self.goals)), dtype=torch.bool)
            for world in range(n):
                pairs = torch.as_tensor(sim.contacts(world)["geom"], dtype=torch.long)
                pairs = pairs[(pairs >= 0).all(1)]
                touching[world] = ((self.labels[:, pairs[:, 0]] + self.labels[:, pairs[:, 1]]) == 3).any(1)
        else:  # MuJoCo Warp's, every world's in one
            contact, count = sim.data.contact, int(sim.data.torch.nacon[0])
            pairs, world = wp.to_torch(contact.geom)[:count].long(), wp.to_torch(contact.worldid)[:count].long()
            hits = (self.labels[:, pairs[:, 0]] + self.labels[:, pairs[:, 1]]) == 3  # (goals, contacts)
            touching = torch.zeros((n, len(self.goals)), dtype=torch.long, device=hits.device)
            touching.index_add_(0, world, hits.T.long())
            touching = touching > 0
        success = torch.ones(n, dtype=torch.bool, device=data.qpos.device)
        xpos = data.xpos
        for index, goal in enumerate(self.goals):
            kind = goal["kind"]
            if kind == "joint":  # the joints' values against the articulation's ranges
                q = data.qpos[:, goal["indices"]]
                bounds = torch.tensor(goal["bounds"], dtype=q.dtype, device=q.device)
                right, left = torch.searchsorted(bounds, q, right=True), torch.searchsorted(bounds, q)
                across = torch.tensor(goal["across"], device=q.device)[right]
                at = torch.tensor([*goal["at"], False], device=q.device)[left]
                matches = torch.where(left == right, across, at)
                success &= matches.all(1) if goal["all"] else matches.any(1)
                continue
            subject = xpos[:, goal["body"]]
            if goal.get("contact") is not None:
                success &= touching[:, index].to(success.device)
            if kind == "on_object":
                relative = subject - xpos[:, goal["support"]]
                planar = torch.sqrt(relative[:, 0] * relative[:, 0] + relative[:, 1] * relative[:, 1])
                success &= (relative[:, 2] >= 0) & (planar < 0.03)
                continue
            half = torch.tensor(goal["size"], dtype=subject.dtype, device=subject.device)
            if kind == "in_object":
                relative = subject - xpos[:, goal["support"]]
            else:
                relative = subject - data.site_xpos[:, goal["site"]]
                orientation = data.site_xmat.reshape(n, -1, 3, 3)[:, goal["site"]]
                if kind == "on_site":
                    relative = (orientation @ relative[..., None])[..., 0]
                    z = relative[:, 2]
                    success &= (relative[:, :2].abs() < half[:2]).all(1) & (z > half[2] - 0.005) & (z < half[2] + 0.10)
                    continue
                half = (orientation @ half).abs()
            floor = torch.tensor([0.0, 0.0, 0.01], dtype=subject.dtype, device=subject.device)
            success &= ((relative > -half - floor) & (relative < half)).all(1)
        return success


GOAL = EnvConfig(
    num_envs=1,
    dt=0.05,
    scene=Scene(str(ROOT / "libero_goal-0" / "scene.xml"), cpu_state=True),
    devices={"robot": SimDriver},  # the arm's seven joints, then the two fingers
    actions=Action(Controller.targets, device="robot"),
    observations={"policy": [Observation(mdp.measurement, device="robot")]},
    components={"seeds": Seeds, "controller": Controller, "goal": Goal},
    terminations={
        "success": Termination(Goal.met),  # LIBERO's done
        "timeout": Termination(mdp.time_out, time_out=True, steps=990),
    },
    resets={"seeds": Reset(Seeds.start)},
    physics=MujocoConfig(),
    renderer="gl",
    cameras=CAMERAS,
    render=CAMERAS["agentview"],
    reset_kinematics=False,  # `Seeds.start` forwards
    sim_steps=25,  # LIBERO's 500 Hz physics
)
"""LIBERO-Goal's task 0; another export: `replace(GOAL, scene=Scene(path, cpu_state=True))`."""
SPATIAL = replace(GOAL, scene=Scene(str(ROOT / "libero_spatial-0" / "scene.xml"), cpu_state=True))
"""LIBERO-Spatial's task 0."""
OBJECT = replace(GOAL, scene=Scene(str(ROOT / "libero_object-0" / "scene.xml"), cpu_state=True))
"""LIBERO-Object's task 0."""
LONG = replace(GOAL, scene=Scene(str(ROOT / "libero_10-0" / "scene.xml"), cpu_state=True))
"""LIBERO-Long's (`libero_10`) task 0."""
NINETY = replace(GOAL, scene=Scene(str(ROOT / "libero_90-0" / "scene.xml"), cpu_state=True))
"""LIBERO-90's task 0."""


__all__ = ["GOAL", "LONG", "NINETY", "OBJECT", "SPATIAL", "Controller", "Goal", "Seeds"]
