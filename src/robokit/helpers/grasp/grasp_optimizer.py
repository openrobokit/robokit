"""GraspOptimizer: hands' poses, joints and contacts on target objects, from a robot-free `GraspOptimizerConfig`."""

import copy
import logging
import math
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import trimesh
import warp as wp

from robokit.assets.robots.end_effectors import dex_spec, finger_of, fingers, hand_module
from robokit.costs.cost import VarKey
from robokit.costs.dense.force_closure_cost import ForceClosureCost
from robokit.costs.dense.grasp_wrench_cost import GraspWrenchCost
from robokit.costs.dense.scene_distance_cost import SceneDistanceCost
from robokit.geom.scene import WarpScene
from robokit.geom.sdf_volume import SdfVolume
from robokit.helpers.grasp.config import GraspContext, GraspOptimizerConfig
from robokit.helpers.grasp.grasp_var import ContactSampler, ContactSamplerConfig, ContactVar
from robokit.helpers.grasp.presets import build_power_grasp_config
from robokit.lie.se3 import se3_to_matrix
from robokit.opt.gd.optimizer import AnnealedGDOptimizer
from robokit.opt.optimizer import Context, ResidualCost
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig
from robokit.opt.var_values import VarValues
from robokit.robo.robot import Robot
from robokit.robo.robot_state import RobotState
from robokit.utils.ee_coord_utils import ee_coord_conversion
from robokit.utils.warp_utils import wp_vec7
from robokit.xform.numpy import quaternion_to_matrix


if TYPE_CHECKING:
    import torch


class GraspOptimizer:
    """Optimize batched grasps of `robot` on `target`: each hand's pose, joints and contacts, scored by `config.terms`.

    Args:
        config: The terms and solver, e.g. a copy of `presets.annealed_gd`; with `stages`, each grasp's best seed wins.
        robot: A floating hand with collision spheres.
        contact_points: JSON of each link's candidate contact points (`RobotSpec.load_contact_points`), or None.
        target: The objects to grasp, one scene per grasp group.
        scene: The collision scene: the targets and their obstacles; None collides with the targets alone.
        fine: The targets' exact geometry, `GraspContext.FINE`; None: `target`.

    Attributes:
        pre_grasp: After a staged solve, each returned grasp's first-stage hand `(q, T_world_base)`.
        squeeze_q: After a staged solve, each returned grasp's joints pressed `config.squeeze` into the object.
    """

    def __init__(
        self,
        config: GraspOptimizerConfig,
        robot: Robot,
        contact_points: Optional[Union[str, Path]],
        target: WarpScene,
        scene: Optional[WarpScene] = None,
        fine: Optional[WarpScene] = None,
    ):
        self.config, self.robot, self.target, self.scene = config, robot, target, scene or target
        self.fine = fine or target
        self.contact_points, self.contact_links = (
            robot.spec.load_contact_points(contact_points) if contact_points is not None else (None, None)
        )
        self.objects: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self.pre_grasp: Optional[Tuple[wp.array, wp.array]] = None
        self.squeeze_q: Optional[wp.array] = None
        self._problems: Dict[int, Any] = {}

    def set_objects(self, centers: np.ndarray, scales: np.ndarray):
        """Each target scene's torque center `(num_scenes, 3)` and length `(num_scenes,)` for `GraspWrenchCost`s."""
        self.objects = (centers, scales)

    def solve(self, q: wp.array, T_world_base: wp.array, seed: int = 0) -> Tuple[RobotState, wp.array]:
        """Optimize grasps from joints `q` `(grasps x seeds, dofs)` and hand poses `T_world_base` vec7, scene-major.

        Example:
            >>> import json, tempfile
            >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
            >>> from robokit.helpers.grasp import presets
            >>> d, sphere = Path(tempfile.mkdtemp()), lambda y: f"[{{center: [0, {y}, 0.04], radius: 0.01}}]"
            >>> spheres = f"{{panda_leftfinger: {sphere(0.01)}, panda_rightfinger: {sphere(-0.01)}}}"
            >>> _ = (d / "spheres.yml").write_text(f"collision_spheres: {spheres}")
            >>> points = {"panda_leftfinger": [[0, 0.01, 0.05]], "panda_rightfinger": [[0, -0.01, 0.05]]}
            >>> _ = (d / "points.json").write_text(json.dumps(points))
            >>> panda = load_robot_description("panda_description")
            >>> robot = Robot.load(panda, load_collision_spheres=True, collision_spheres_path=d / "spheres.yml")
            >>> box = WarpScene(1, "cpu").add("box", np.full((1, 3), 0.02))
            >>> optimizer = GraspOptimizer(presets.build_lm_config(num_contacts=2), robot, d / "points.json", box)
            >>> q = wp.array(np.tile(robot.spec.midrange_q, (2, 1)), dtype=wp.float32, device="cpu")
            >>> T = wp.array(np.tile([0.0, 0.0, -0.6, 1.0, 0.0, 0.0, 0.0], (2, 1)), dtype=wp_vec7, device="cpu")
            >>> hands, costs = optimizer.solve(q, T)
            >>> hands.q.shape, costs.shape
            ((2, 8), (2,))

        Returns:
            The optimized hands and each grasp's final cost `(batch / seeds,)`.
        """
        config, device, batch = self.config, q.device, q.shape[0]
        if config.stages and (config.rank is None or not isinstance(config.solver, PopulationSolverConfig)):
            raise ValueError("A staged GraspOptimizerConfig needs a population solver and a rank to pick seeds by.")
        built = batch in self._problems
        if not built:  # build every stage's variables, terms and solver for this batch size, once
            state = self.robot.state(q=wp.clone(q), T_world_base=wp.clone(T_world_base))
            state.clamp_q_on_integrate = True  # every step lands inside the joint limits
            state.base_step_scale = config.base_step_scale
            variables: Dict[Any, Any] = {VarKey.ROBOT: state}
            contact_terms = [t for t in config.terms if isinstance(t, (SceneDistanceCost, ForceClosureCost))]
            if contact_terms:
                if self.contact_points is None or self.contact_links is None:
                    raise ValueError("Contact-point terms need the GraspOptimizer's contact_points.")
                variables[VarKey.CONTACTS] = ContactVar(
                    self.contact_points,
                    self.contact_links,
                    state.batch_size,
                    max(t.num_contact_points for t in contact_terms),
                    config.switch_probability,
                    seed=seed,
                    device=device,
                )
            var = VarValues(variables)
            scene_indices = wp.array(np.arange(self.target.num_scenes, dtype=np.int32), dtype=wp.int32, device=device)
            context: Dict[Context, Any] = {
                GraspContext.TARGET: self.target,
                GraspContext.SCENE: self.scene,
                GraspContext.SCENE_INDICES: scene_indices,
                GraspContext.FINE: self.fine,
            }

            def build(templates: List[ResidualCost], var: VarValues) -> List[ResidualCost]:
                """Each template's term for `var`; a force-closure term reads its own distance term's query."""
                built: Dict[int, ResidualCost] = {}  # by template id: a dataclass term has no hash
                for template in templates:
                    term = copy.copy(template)
                    term.resolve(var, context)
                    if term.active:
                        built[id(template)] = term
                for term in built.values():
                    if isinstance(term, ForceClosureCost) and term.distance_term is not None:
                        term.distance_term = built[id(term.distance_term)]
                return list(built.values())

            terms = build(config.terms, var)
            if isinstance(config.solver, PopulationSolverConfig):
                samplers = [
                    replace(s, seed=seed) if isinstance(s, ContactSamplerConfig) else s for s in config.solver.samplers
                ]
                solver = PopulationSolver([terms], replace(config.solver, samplers=samplers), device)
            else:
                solver = AnnealedGDOptimizer(terms, replace(config.solver, seed=seed), device)
            stages = [(var, solver, terms, 0)]
            seeds = config.solver.num_candidates[0] if isinstance(config.solver, PopulationSolverConfig) else 1
            grasps, dofs = batch // seeds, self.robot.num_actuated_joints
            for stage in config.stages:  # each its own variables (its seeds), terms and solver
                width = stage.solver.num_candidates[0]
                if not stage.keep and width != seeds:
                    raise ValueError(
                        f"A stage without keep refines all {seeds} seeds of its previous one, not {width}."
                    )
                seeds, size = width, grasps * width
                state = self.robot.state(
                    q=wp.zeros((size, dofs), dtype=wp.float32, device=device),
                    T_world_base=wp.zeros(size, dtype=wp_vec7, device=device),
                )
                state.clamp_q_on_integrate = True
                state.base_step_scale = config.base_step_scale
                stage_var = VarValues({VarKey.ROBOT: state})
                stage_terms = build(stage.terms, stage_var)
                mask = np.r_[np.zeros(6), np.ones(dofs)]  # the wrist held, the fingers free
                held = wp.array(mask, dtype=wp.float32, device=device) if stage.hold_wrist else None
                stage_solver = PopulationSolver([stage_terms], stage.solver, device, active_dof_mask=held)
                stages.append((stage_var, stage_solver, stage_terms, stage.keep))
            rank = None
            if config.rank is not None:
                rank = (build([config.rank.wrench], var)[0], build(config.rank.collisions, var))
            self._problems[batch] = (stages, rank, grasps)
        stages, rank, grasps = self._problems[batch]
        if len(stages) == 1:  # one solve; once built, refill its variables and reseed, keeping its graphs
            var, solver, terms, _ = stages[0]
            self._prepare_wrench_terms(terms, var)
            if built:
                state = cast(RobotState, var.get(VarKey.ROBOT))
                wp.copy(state.q, q)
                wp.copy(state.T_world_base, T_world_base)
                var.invalidate()
                if VarKey.CONTACTS in var:
                    cast(ContactVar, var.get(VarKey.CONTACTS)).reset(seed)
                if isinstance(solver, PopulationSolver):
                    for sampler in solver.samplers:
                        if isinstance(sampler, ContactSampler):
                            sampler.seed = seed
                else:
                    solver.config = replace(solver.config, seed=seed)
            values, costs = solver.solve(var)
            return cast(RobotState, values.get(VarKey.ROBOT)), costs

        def score(var: VarValues) -> np.ndarray:
            """The rank of every seed at `var`: worst wrench error, plus 1000 if a contact misses or penetrates."""
            wrench, collisions = rank
            self._prepare_wrench_terms([wrench], var)
            r = wrench.compute_weighted_residual(var).numpy()
            m = wrench.num_contact_points
            worst = (np.linalg.norm(r[:, m:].reshape(len(r), -1, 6), axis=-1) / wrench.wrench_weight).max(1)
            apart = (np.abs(r[:, :m]) / wrench.distance_weight).mean(1)
            penetration = np.zeros_like(worst)
            for term in collisions:  # the deepest penetration (m)
                term.precompute(var)
                penetration = np.maximum(penetration, term.compute_weighted_residual(var).numpy().max(1))
            gate = (apart > config.rank.max_distance) | (penetration > config.rank.max_penetration)
            return worst + np.float32(1000.0) * gate

        populations, origin = [], np.arange(batch)  # each stage's seeds, and each seed's first-stage seed
        for k, (var, solver, terms, keep) in enumerate(stages):
            state = cast(RobotState, var.get(VarKey.ROBOT))
            if k == 0:
                wp.copy(state.q, q)
                wp.copy(state.T_world_base, T_world_base)
            else:
                index = np.arange(len(origin))
                if keep:  # each grasp's best `keep` seeds, best first
                    ranked = score(solver_var).reshape(grasps, -1)
                    index = np.argsort(ranked, axis=1, kind="stable")[:, :keep] + np.arange(grasps)[:, None] * len(
                        ranked[0]
                    )
                    index = index.reshape(-1)
                prev_q, prev_base = populations[-1]
                wp.copy(state.q, wp.array(prev_q.numpy()[index], dtype=wp.float32, device=device))
                wp.copy(state.T_world_base, wp.array(prev_base.numpy()[index], dtype=wp_vec7, device=device))
                origin = origin[index]
            self._prepare_wrench_terms(terms, var)
            var.invalidate()
            for term in terms:  # a tracking energy aims at the contacts the previous stage chose
                if isinstance(term, GraspWrenchCost) and term.energy == "track":
                    term.capture_targets(var)
                    var.invalidate()
            solver.solve(var)
            solver_var = solver.final_var
            pop = cast(RobotState, solver_var.get(VarKey.ROBOT))
            populations.append((wp.clone(pop.q), wp.clone(pop.T_world_base)))
        ranked = score(solver_var).reshape(grasps, -1)
        best = ranked.argmin(1) + np.arange(grasps) * len(ranked[0])
        q_best, base_best = (x.numpy()[best] for x in populations[-1])
        first_q, first_base = (x.numpy()[origin[best]] for x in populations[0])
        self.pre_grasp = (
            wp.array(first_q, dtype=wp.float32, device=device),
            wp.array(first_base, dtype=wp_vec7, device=device),
        )
        self.squeeze_q = None
        wrenches = [t for t in stages[-1][2] if isinstance(t, GraspWrenchCost)]
        if config.squeeze > 0 and wrenches:  # the joints along J^T n, every contact pushed along its inward normal
            wrench, m = wrenches[0], wrenches[0].num_contact_points
            wrench.compute_weighted_residual(solver_var)
            J = wrench.compute_weighted_jacobian_analytic(solver_var).numpy()[best, :m, 6:] / wrench.distance_weight
            dq = -J.sum(1)
            depth = -(J @ dq[..., None])[..., 0].mean(1, keepdims=True)
            dq = dq * np.float32(config.squeeze) / np.maximum(depth, np.float32(1e-6))
            self.squeeze_q = wp.array(q_best + dq, dtype=wp.float32, device=device)
        hands = self.robot.state(
            q=wp.array(q_best, dtype=wp.float32, device=device),
            T_world_base=wp.array(base_best, dtype=wp_vec7, device=device),
        )
        return hands, wp.array(ranked.min(1), dtype=wp.float32, device=device)

    def _prepare_wrench_terms(self, terms: List[ResidualCost], var: VarValues):
        """Give `GraspWrenchCost`s the objects' torque centers and lengths, and cold-start their inner QPs."""
        for term in terms:
            if isinstance(term, GraspWrenchCost):
                if self.objects is None:
                    raise ValueError("GraspWrenchCost needs GraspOptimizer.set_objects(centers, scales) first.")
                term.set_objects(*self.objects)
                term.reset_forces()

    def solve_torch(
        self, q: "torch.Tensor", T_world_base: "torch.Tensor", seed: int = 0
    ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        """`solve` on joints `(batch, dofs)` and poses `(batch, 7)`; returns copies of both, and the costs."""
        state, costs = self.solve(
            wp.from_torch(q.float().contiguous()), wp.from_torch(T_world_base.float().contiguous(), dtype=wp_vec7), seed
        )
        return wp.to_torch(state.q).clone(), wp.to_torch(state.T_world_base).clone(), wp.to_torch(costs).clone()


def generate_grasps(
    urdf: Path, R0: np.ndarray, seed: int, hand: str = "sharpa", turns: Sequence[float] = (0.0,), mirror: bool = False
) -> Dict[str, np.ndarray]:
    """Power grasps of a tool's handle for the left Sharpa (or `hand`), lowest energy first, at most 64 that differ.

    Args:
        urdf: The tool's URDF, its collision meshes convex pieces.
        R0: The tool's rotation where it rests on the table `(3, 3)`.
        seed: The seeds' and the annealing's seed.
        hand: The iiwa14's hand (`end_effectors.NAMES`): the left Sharpa, or another's right hand.
        turns: Each grasp also turned by these angles about the handle, deg, where its links stay off the table.
        mirror: The grasps mirrored for the right Sharpa: `R0` is of the Vega's task, the iiwa14's mirrored in x.

    Returns:
        The hand's joints `q` and link positions `link_pos` in the tool's frame, with `joint_names` and `link_names`.

    Example:
        >>> # xdoctest: +SKIP  (minutes on a GPU)
        >>> from robokit.assets import fetch
        >>> tool = "datasets/dextoolbench/objects/hammer/claw_hammer"
        >>> urdf = fetch([f"{tool}/**"]) / tool / "claw_hammer_decomposed.urdf"
        >>> G = generate_grasps(urdf, np.eye(3), seed=0)
        >>> 0 < len(G["q"]) <= 64
        True
    """
    import torch

    from robokit.sim import build_sim
    from robokit.xform.warp.torch_wrappers import matrix_to_quaternion

    x0 = 0.03  # the handle's point the grasps centre on, m along the tool's x
    flip = np.diag([1.0, 1.0, -1.0]) if mirror else np.eye(3)  # the mirrored tool flipped across its symmetric z
    if mirror:
        R0 = np.diag([-1.0, 1.0, 1.0]) @ R0 @ flip  # unmirrored: the left hand's task
    gx = -np.sign(R0[0, 0]) * R0[:, 0]
    gz = np.array([0, 0, -1.0]) + gx[2] * gx
    gz /= np.linalg.norm(gz)
    R_tool_F = R0.T @ np.c_[gx, np.cross(gz, gx), gz]

    # --- the tool in F, split into the handle (target) and the rest (obstacles); the table top where it rests ---
    tmp = Path(tempfile.mkdtemp())
    pieces = []
    for c in ET.parse(urdf).getroot().find("link").findall("collision"):
        mesh = c.find("geometry/mesh")
        piece = trimesh.load(urdf.parent / mesh.attrib["filename"], force="mesh")
        piece.vertices = piece.vertices * np.array(mesh.get("scale", "1 1 1").split(), float) @ R_tool_F  # into F
        pieces.append(piece)
    near = [p.bounds[0, 0] < x0 + 0.05 and p.bounds[1, 0] > x0 - 0.05 for p in pieces]
    handle, rest = [p for p, n in zip(pieces, near) if n], [p for p, n in zip(pieces, near) if not n]
    trimesh.util.concatenate(handle).export(tmp / "handle.obj")
    table_z = float(max(p.vertices[:, 2].max() for p in pieces))
    cy, cz = (float(v) for v in np.concatenate([p.vertices for p in handle]).mean(0)[1:])  # the handle's axis
    dev = "cuda"
    volume = SdfVolume.from_mesh(str(tmp / "handle.obj"), 0.0015, 0.06, device=dev, cache=True)
    boxes = [([x0, 0.0, table_z - 0.007 + 0.05], [0.4, 0.4, 0.05])] + [(p.bounds.mean(0), p.extents / 2) for p in rest]
    poses = se3_to_matrix(
        wp.array(np.array([[*c, 1.0, 0.0, 0.0, 0.0] for c, _ in boxes], np.float32), dtype=wp_vec7, device=dev)
    )
    target = WarpScene(1, dev).add("volume", [volume])
    collision = WarpScene(1, dev).add("volume", [volume]).add("box", [h for _, h in boxes], poses=poses)

    # --- the hand from its asset module: the left Sharpa with narrower limits, or another's right ---
    a, sharpa, four = hand_module(hand), hand_module("sharpa"), ("index", "middle", "ring", "pinky")
    if hand == "sharpa":
        files = (a.URDF_PATH_LEFT, a.COLLISION_SPHERE_PATH_LEFT, a.SPHERE_SELF_COLLISION_IGNORE_PATH_LEFT)
        contacts = a.CONTACT_POINTS_DIR_LEFT / "contact_points.json"
    else:
        files = (a.URDF_PATH_RIGHT, a.COLLISION_SPHERE_PATH_RIGHT, a.SPHERE_SELF_COLLISION_IGNORE_PATH_RIGHT)
        contacts = a.CONTACT_POINTS_PATH_RIGHT
    robot = Robot.load(
        files[0],
        load_meshes=True,
        load_collision_spheres=True,
        collision_spheres_path=files[1],
        self_collision_ignore_path=files[2],
    )
    spec, names = robot.spec, robot.spec.actuated_joint_names
    if hand == "sharpa":
        limits = {"left_thumb_CMC_AA": (-0.3491, 0.1309), **{f"left_{f}_MCP_AA": (-0.03491, 0.03491) for f in four}}
        for j, lim in limits.items():
            spec.joint_limits[spec.joint_names.index(j)] = spec.actuated_joint_limits[names.index(j)] = lim
        # the palm, the thumb's tip and the fingers' middle links pulled onto the handle, the palm hardest
        touch_links = ["left_hand_C_MC", "left_thumb_DP"] + [f"left_{f}_MP" for f in four]
        q0 = {"left_thumb_CMC_FE": 0.8, "left_thumb_MCP_FE": 0.3, "left_thumb_IP": 0.3, "left_pinky_CMC": 0.1}
        q0.update({f"left_{f}_{j}": v for f in four for j, v in (("MCP_FE", 0.5), ("PIP", 0.5), ("DIP", 0.3))})
        root, B, o = "left_hand_C_MC", np.eye(3, dtype=np.float32), np.zeros(3)
    else:  # the seeds below place the Sharpa's root: its palm and knuckles' centre, for this hand's root
        knuckles = []  # each hand's MJCF with its root at the origin, and its index and last knuckles' centre at rest
        for m in (a, sharpa):
            mj = dex_spec(m)
            mj.body(m.DEX_ROOT_RIGHT).pos, mj.body(m.DEX_ROOT_RIGHT).quat = [0, 0, 0], [1, 0, 0, 0]
            model = mj.compile()
            xanchor = build_sim(model, "mujoco", 1, cpu_state=True).data.xanchor.numpy()[0]
            flex = [model.joint(m.DEX_FLEX_RIGHT[f]).id for f in (fingers(m)[1], fingers(m)[-1])]
            knuckles.append((model, xanchor[flex].mean(0)))
        (model, knuckle), (_, sharpa_knuckle) = knuckles  # the MJCF's root is the URDF's mount link
        owner, tips = finger_of(a, model), a.DEX_TIPS_RIGHT
        palm = next(
            model.body_parentid[b] for b in range(model.nbody) if owner[b] == 1 and owner[model.body_parentid[b]] != 1
        )
        touch_links = [model.body(palm).name, tips["thumb"][0]] + [
            model.body(model.body_parentid[model.body(tips[f][0]).id]).name for f in fingers(a)[1:]]  # fmt: skip
        abd = {re.sub(r"_xh$", "", j) for j in a.DEX_ABD_RIGHT.values()}  # XHand's MJCF names its joints `<URDF>_xh`
        q0 = {n: 0.0 if n in abd else 0.4 for n in names}
        root, T = robot.link_names[0], robot.forward_kinematics_numpy(np.zeros(len(q0)))
        A = ee_coord_conversion(a.DEX_PALM_RIGHT, sharpa.EE_COORD_SPEC_LEFT)  # the Sharpa's root <- this hand's mount
        mount = robot.link_names.index(a.DEX_ROOT_RIGHT)
        R_mount_root = quaternion_to_matrix(T[mount, 3:].astype(float)).T
        B = (A @ R_mount_root).astype(np.float32)  # the Sharpa's root <- this hand's root
        o = sharpa_knuckle - A @ (knuckle - R_mount_root @ T[mount, :3])
    optimizer = GraspOptimizer(build_power_grasp_config(touch_links), robot, contacts, target, collision)
    lim = torch.from_numpy(spec.actuated_joint_limits).float().to(dev)

    # --- seeds: the palm tilted by `th` about the handle from straight above, the fingers across the handle ---
    N, g = 8192, torch.Generator(device=dev).manual_seed(seed)
    U = lambda lo, hi: lo + (hi - lo) * torch.rand(N, generator=g, device=dev)
    th, psi = U(-math.radians(60), math.radians(60)), U(-math.radians(20), math.radians(20))
    xc = U(x0 - 0.065, x0 + 0.045)  # centred within the target's x range
    coin = torch.where(torch.rand(N, generator=g, device=dev) < 0.5, -1.0, 1.0)  # fingers over the handle's top
    s, zero = torch.where(th.abs() < math.radians(20), coin, -torch.sign(th)), torch.zeros_like(th)
    ax = torch.stack([zero, -torch.sin(th), torch.cos(th)], -1)
    f = s[:, None] * torch.stack([zero, torch.cos(th), torch.sin(th)], -1)
    f = f * torch.cos(psi)[:, None] + torch.cross(ax, f, dim=-1) * torch.sin(psi)[:, None]
    R = torch.stack([ax, torch.cross(f, ax, dim=-1), f], -1)  # hand x = palm normal, z = fingers
    P = torch.stack([U(0.042, 0.055), zero, U(0.06, 0.095)], -1)  # the handle's axis in the hand's frame, near knuckles
    t = torch.stack([xc, zero + cy, zero + cz], -1) - (R @ P[..., None])[..., 0]
    if hand != "sharpa":
        t, R = t + R @ torch.tensor(o, dtype=torch.float32, device=dev), R @ torch.from_numpy(B).to(dev)
    q = torch.tensor([q0.get(n, 0.0) for n in names], device=dev).expand(N, -1)
    q = (q + 0.1 * torch.randn(q.shape, generator=g, device=dev)).clamp(lim[:, 0], lim[:, 1])
    q, base, energy = optimizer.solve_torch(q, torch.cat([t, matrix_to_quaternion(R)], -1), seed=seed)

    # --- keep grasps off the table, tipped under 70 deg, with the thumb and all but one middle link near the handle ---
    state = robot.state(q=wp.from_torch(q), T_world_base=wp.from_torch(base, dtype=wp_vec7))
    robot.transform_collision_spheres(robot.forward_kinematics(state))
    fk = wp.to_torch(se3_to_matrix(state.T_world_link))  # (N, L, 4, 4) in F
    radii = torch.from_numpy(spec.collision_sphere_radii).float().to(dev)
    centers, sph_link = wp.to_torch(state.collision_sphere_centers_world), spec.collision_spheres_link_indices
    max_z = (centers[..., 2] + radii).max(-1).values.cpu().numpy()
    mesh = WarpScene(1, dev).add("mesh", [str(tmp / "handle.obj")])
    dist, _, cp = mesh.query_sdf_torch(
        centers.reshape(-1, 3), torch.tensor([0, centers.shape[0] * centers.shape[1]], device=dev)
    )
    gap, cp = dist.reshape(N, -1) - radii, cp.reshape(N, -1, 3)
    touch_ok, contact = torch.zeros(N, len(touch_links), dtype=torch.bool, device=dev), torch.zeros(N, 3, device=dev)
    for i, ln in enumerate(touch_links):
        on = torch.from_numpy(sph_link == robot.link_names.index(ln)).to(dev)
        gi = gap[:, on]
        k = gi.abs().argmin(-1)
        touch_ok[:, i] = gi.gather(1, k[:, None])[:, 0].abs() < 0.004
        contact += cp[:, on][torch.arange(N), k] / len(touch_links)
    touch_ok, contact = touch_ok.cpu().numpy(), contact.cpu().numpy()
    pen, energy = (-gap).clamp(min=0).max(-1).values.cpu().numpy(), energy.cpu().numpy()
    normal = fk[:, robot.link_names.index(root), :3, :3].cpu().numpy() @ B[0]  # the palm's normal
    theta = np.degrees(np.arctan2(-normal[:, 1], normal[:, 2]))
    ok = (
        (max_z < table_z - 0.003)
        & touch_ok[:, 1]
        & (touch_ok[:, 2:].sum(1) >= len(touch_links) - 3)
        & (pen < 0.003)
        & (np.abs(theta) < 70)
    )
    ok &= (contact[:, 0] > x0 - 0.07) & (contact[:, 0] < x0 + 0.05)
    kept = []
    for i in np.argsort(np.where(ok, energy, np.inf))[: ok.sum()]:
        if all(abs(theta[i] - theta[j]) > 3 or abs(contact[i, 0] - contact[j, 0]) > 0.005 for j in kept):
            kept.append(int(i))
    kept = kept[:64]
    logging.getLogger("robokit").info(f"[grasp] kept {len(kept)} of {ok.sum()} that pass, {N} seeds")
    # --- each kept grasp, and turned about the handle's axis where its links stay 2.5 mm off the table ---
    link_pos, axis, rows = fk[kept, :, :3, 3].cpu().numpy(), np.array([0.0, cy, cz]), []
    for n, i in enumerate(kept):
        for phi in turns:
            c, d = math.cos(math.radians(phi)), math.sin(math.radians(phi))
            turned = (link_pos[n] - axis) @ np.array([[1, 0, 0], [0, c, -d], [0, d, c]]).T + axis
            if not phi or turned[:, 2].max() <= table_z - 0.0025:
                rows.append((i, phi, turned if phi else link_pos[n]))
    ids, side = [i for i, _, _ in rows], ("left_", "right_" if mirror else "left_")
    return {
        "q": q[ids].cpu().numpy(),
        "joint_names": np.array([n.replace(*side) for n in names]),
        "link_names": np.array([n.replace(*side) for n in robot.link_names]),
        "link_pos": np.array([p for _, _, p in rows]) @ R_tool_F.T @ flip,
        "phi": np.array([phi for _, phi, _ in rows]),
        "energy": energy[ids],
    }


__all__ = ["GraspOptimizer", "generate_grasps"]
