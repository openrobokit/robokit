# pyright: reportGeneralTypeIssues=false
import ast
import importlib.util
import io
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import trimesh
import warp as wp
import yourdfpy
from robot_descriptions.loaders.yourdfpy import load_robot_description

import robokit
import robokit.opt.fused.cuda as cuda_backend
from robokit.assets.robots.arms import ur5e
from robokit.assets.robots.assembly import g1_inspire
from robokit.costs.composite_cost import CompositeCost
from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.force_closure_cost import ForceClosureCost
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.dense.interaction_mesh_cost import InteractionMeshCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.scene_distance_cost import SceneDistanceCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.costs.dense.velocity_limit_cost import VelocityLimitCost
from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.costs.sparse.trajectory_limit_cost import TrajectoryLimitCost
from robokit.costs.sparse.trajectory_position_cost import TrajectoryContactCost, TrajectoryPositionCost
from robokit.costs.sparse.trajectory_retargeting_cost import TrajectoryRetargetingCost
from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.geom import WarpScene
from robokit.helpers.grasp import ContactVar
from robokit.helpers.motion_plan.constant_step import TimingVar
from robokit.opt.fused import RES, Around, Entry, FusedCost, FusedEvaluator, FusedLayout, FusionError, entry, fused_func
from robokit.opt.fused.team import TeamPolicy
from robokit.opt.gd.optimizer import AnnealedGDConfig, AnnealedGDOptimizer, GDOptimizer, GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizer, LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizer, LMOptimizerConfig
from robokit.opt.optimizer import Cost, EagerCost, Optimizer, sparse_cost_and_gradient
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.sampler import GaussianSamplerConfig
from robokit.opt.var_values import VarValues, VectorVar
from robokit.robo import Robot, RobotState
from robokit.utils.warp_utils import wp_vec7
from tests.fused_optimizers import FusedAnnealedGD, FusedGD, FusedLBFGS, FusedLM


requires_cuda = pytest.mark.skipif(not wp.is_cuda_available(), reason="FusedLM fuses on CUDA")


@wp.struct
class _Marks:
    marks: wp.array1d(dtype=wp.float32)


def _marker(value: float) -> Any:
    """A `wp.func` marking each step taken by `value`: one factory's, so all of them share one key (`f.key`)."""

    def mark(a: _Marks, b: int):
        a.marks[b] = value

    return wp.func(mark, module="unique")


@wp.func
def _count(a: _Marks, b: int):
    a.marks[b] = a.marks[b] + 1.0


class _EagerConfiguration(ConfigurationCost, EagerCost):
    """A configuration term with (empty) eager hooks: LM records its propose and accept graphs apart."""


@pytest.fixture(autouse=True, scope="module")
def statics_resolve():
    """After the tests, no fused kernel or shared function resolves `wp.static` at codegen or hashes `e.x` as global."""
    yield
    shadowed = []  # the functions hashing a local's attribute as a global's (their hash changing as they build)
    # each adjoint with a static Warp resolves at codegen: the fused modules reaching it (a kernel's own: two)
    reach: Dict[Any, set] = {}
    context = wp._src.context if tuple(int(x) for x in wp.__version__.split(".")[:2]) >= (1, 10) else wp.context
    for name, module in list(context.user_modules.items()):
        seen, todo = set(), [k.adj for k in module.kernels.values()] if name.startswith("_flm_") else []
        reach.update({adj: {name, "(a kernel)"} for adj in todo if adj.has_unresolved_static_expressions})
        while todo:
            adj = todo.pop()
            if adj.has_unresolved_static_expressions:
                reach.setdefault(adj, set()).add(name)
            # the functions its wp.static calls name (Warp 1.10: `static_expressions`), and the ones it calls
            statics = vars(adj).get("resolved_static_expressions") or vars(adj).get("static_expressions", {})
            consts, _, funcs = adj.get_references()
            nodes = [n for n in ast.walk(adj.tree) if isinstance(n, ast.Name)]  # (Warp 1.10 makes some without ctx)
            local = {*adj.arg_types, *(n.id for n in nodes if isinstance(vars(n).get("ctx"), ast.Store))}
            shadowed += [f"{adj.fun_name}: {c}" for c in consts if "." in c and c.split(".")[0] in local]
            for f in [*funcs, *(v for v in statics.values() if isinstance(v, wp.Function))]:
                if f not in seen and not f.is_builtin():
                    seen.add(f)
                    todo += [o.adj for o in (f, *f.user_overloads.values(), *f.user_templates.values())]
    shared = {adj.fun_name: sorted(names) for adj, names in reach.items() if len(names) > 1}
    assert not shared, (shared, sorted(set(shadowed)))
    assert not shadowed, (shared, sorted(set(shadowed)))


_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


_H1_SPHERES = """collision_spheres:
  pelvis: [{center: [0.0, 0.0, 0.0], radius: 0.15}]
  left_ankle_link: [{center: [0.05, 0.0, -0.05], radius: 0.05}, {center: [-0.03, 0.0, -0.05], radius: 0.05}]
  right_elbow_link: [{center: [0.1, 0.0, 0.0], radius: 0.06}]
  torso_link: [{center: [0.0, 0.0, 0.25], radius: 0.12}]
"""


def _robot(name: str) -> Robot:
    if name == "h1":  # a few spheres of our own, for the scene terms
        path = Path(pytest.importorskip("tempfile").mkdtemp()) / "h1_spheres.yaml"
        path.write_text(_H1_SPHERES)
        return Robot.load(
            load_robot_description("h1_description"), load_collision_spheres=True, collision_spheres_path=path
        )
    if name == "panda":  # the local panda with its fingers fixed: the arm alone
        urdf = (_FIXTURES / "panda.urdf").read_text().replace('type="prismatic"', 'type="fixed"')
        urdf = urdf.replace('<mimic joint="panda_finger_joint1"/>', "")
        return Robot.load(
            yourdfpy.URDF.load(io.BytesIO(urdf.encode()), load_meshes=False, build_collision_scene_graph=False),
            load_collision_spheres=True,
            collision_spheres_path=_FIXTURES / "franka_collision_spheres.yaml",
        )
    if name == "ur5e":
        return Robot.load(str(ur5e.URDF_PATH))
    return Robot.load(load_robot_description(f"{name}_description"))


def _problem(name: str, B: int, seed: int = 0) -> Tuple[Robot, List[int], wp.array, Callable[[], RobotState]]:
    robot = _robot(name)
    floating = name not in ("panda", "ur5e")
    names = {
        "panda": ("panda_link8",),
        "ur5e": ("tool0",),
        "g1": ("pelvis", "left_ankle_roll_link", "right_wrist_yaw_link"),
        "h1": ("pelvis", "left_ankle_link", "right_elbow_link"),
    }[name]
    links = [robot.spec.link_names.index(n) for n in names]
    rng = np.random.default_rng(seed)
    nq = robot.spec.num_actuated_joints
    lim = robot.spec.actuated_joint_limits
    q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.random((B, nq))).astype(np.float32)
    q0 = (q_true + 0.2 * rng.normal(size=(B, nq))).astype(np.float32)
    base = np.tile(np.array([0, 0, 0.8, 1, 0, 0, 0], np.float32), (B, 1)) if floating else None
    base0 = None if base is None else base + np.array([0.02, -0.01, 0.03, 0, 0, 0, 0], np.float32)
    targets = wp.from_numpy(robot.forward_kinematics_numpy(q_true, base)[:, links].astype(np.float32), dtype=wp_vec7)

    def state() -> RobotState:
        return robot.state(
            q=wp.from_numpy(q0, dtype=wp.float32),
            T_world_base=None if base0 is None else wp.from_numpy(base0, dtype=wp_vec7),
        )

    return robot, links, targets, state


def _scene(floating: bool) -> WarpScene:
    """Boxes, a sphere and the floor around the robot's reach, so some solutions touch them."""

    def poses(*xyz: Sequence[float]) -> wp.array:
        m = np.tile(np.eye(4, dtype=np.float32), (len(xyz), 1, 1))
        m[:, :3, 3] = xyz
        return wp.array(m, dtype=wp.mat44, device=wp.get_device())

    scene = WarpScene(1, wp.get_device())
    if floating:
        scene.add("box", [[0.1, 0.3, 0.2]], poses=poses((0.3, 0.0, 0.9)))
    else:
        he = np.array([[0.1, 0.3, 0.05], [0.05, 0.05, 0.3]])
        scene.add("box", he, poses=poses((0.45, 0.0, 0.35), (0.0, 0.4, 0.3)))
        scene.add("sphere", [0.12], poses=poses((0.3, -0.3, 0.5)))
    scene.add("plane")
    return scene


class _UnfusedPosition(PositionCost):
    """A position term without device functions: fusing it raises."""

    def compute_weighted_residual_and_jacobian_func(self, state: RobotState, layout: FusedLayout) -> None:
        return None


class _FarSmoothness(TrajectorySmoothnessCost):
    """A smoothness term asking 256 unread vec4s a frame more: a long trajectory past a block's shared memory."""

    def get_shared_memory(self, state: RobotState, layout: FusedLayout) -> Tuple[int, int]:
        n = super().get_shared_memory(state, layout)
        return n[0] + (1 << 8), n[1]


@wp.struct
class _KeptArgs:
    pass


class _FirstKept(FusedCost):
    """A frame's items 1 and 2 of three kept (row r = i + 1, no derivative; `every`: all, no scan): `per_block` rows."""

    var_key = VarKey.ROBOT

    def __init__(self, frames: int, most: int, least: bool = False, every: bool = False):
        self.frames, self.most, self.least, self.every = frames, most, least, every

    @property
    def residual_dim(self) -> int:
        return 3 * self.frames

    def compute_weighted_residual(self, var_values: VarValues, *args: Any, **kwargs: Any) -> wp.array:
        raise NotImplementedError("fused only")

    def get_item_count(self, state: RobotState, width: int) -> int:
        return 8  # (copies, unless one is forced)

    def get_shared_memory(self, state: RobotState, layout: FusedLayout) -> Tuple[int, int]:
        return layout.item_rows_memory(3, per_block=True)

    def fused_args(self, state: RobotState, layout: FusedLayout) -> _KeptArgs:
        return _KeptArgs()

    def fused_static(self, state: RobotState, layout: FusedLayout) -> tuple:
        return (self.most, self.least, self.every)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        Row = wp.types.vector(length=layout.columns, dtype=wp.float32)

        def setup(p: _KeptArgs, k: Any) -> int:
            return 0

        def scan(p: _KeptArgs, k: Any, ctx: int, i: int, v: Any):
            return i > 0, wp.vec4(0.0), wp.vec4(0.0)

        def row(p: _KeptArgs, k: Any, i: int, a: wp.vec4, b: wp.vec4, v: Any):
            return float(i + 1), Row()

        def key(p: _KeptArgs, k: Any, i: int, a: wp.vec4, b: wp.vec4, v: Any, j: int):
            return float(j), j

        least = (key, 2) if static[1] else None  # (`per_block` rows take none: raises)
        every = static[2]  # (no scan, the documented form: every item a row)
        return layout.item_rows(
            setup, None if every else scan, row, 3, _KeptArgs, static, most=static[0], least=least, per_block=True
        )


@wp.kernel
def _unit_rows(row_offset: int, rows: int, out: wp.array2d(dtype=wp.float32)):
    i = wp.tid()
    for r in range(rows):
        out[i, row_offset + r] = 1.0


class _UnitRows(FusedCost):
    """Unit rows on a `VectorVar`: one raw ("square"), or four an entry in `own(2)`'s shares ("add", "quadratic")."""

    residual_weight = None

    def __init__(self, key: Any, mode: str):
        self.var_key, self.mode = key, mode

    @property
    def residual_dim(self) -> int:
        return {"square": 1, "add": 8, "quadratic": 12}[self.mode]

    def compute_weighted_residual(self, var_values: VarValues, out_residual: Any = None, row_offset: int = 0) -> Any:
        if out_residual is None:
            out_residual = wp.empty((var_values.batch_size, self.residual_dim), device=var_values.device)
        wp.launch(_unit_rows, var_values.batch_size, inputs=[row_offset, self.residual_dim], outputs=[out_residual])
        return out_residual

    def get_item_count(self, state: Any, width: int) -> int:
        return 1 if self.mode == "square" else 4  # (shares: four copies)

    def fused_args(self, state: Any, layout: FusedLayout) -> _KeptArgs:
        return _KeptArgs()

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        return (self.mode,)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        own, aq = layout.own(2), layout.add_quadratic()
        if static[0] == "square":

            def square(p: _KeptArgs, x: VectorVar.Fused, s: layout.Sums) -> layout.Sums:
                return aq(s, x, RES, RES, wp.where(x.thread == 0, 1.0, 0.0))  # (its raw square, thread 0's)

            return square
        if static[0] == "quadratic":

            def quadratic(
                p: _KeptArgs,
                x: VectorVar.Fused,
                s: layout.Sums,
                shared_vec4: layout.shared_vec4,
                shared_int: layout.shared_int,
            ) -> layout.Sums:
                en, _q = own(x, 0)
                n = float(0.0)
                for _i in range(en.part, 4, en.parts):  # (its share of the four; an entry off: none added)
                    s = aq(s, x, en, 1.0)
                    s = aq(s, x, en, RES, 1.0)
                    n += 1.0
                s = aq(s, x, en, en, n, shared_vec4)  # (every lane: a pair and an element shuffle masks)
                h = wp.mat44()  # its derivatives again as its element's
                h[0, 0] = n
                return aq(s, x, en, wp.vec4(n, 0.0, 0.0, 0.0), h)

            return quadratic
        add = layout.add()

        def shared(p: _KeptArgs, x: VectorVar.Fused, s: layout.Sums) -> layout.Sums:
            en, _q = own(x, 0)  # (not `e`: Warp hashes `e.index` as `wp.e`)
            for _i in range(en.part, 4, en.parts):  # (its share of the four)
                s = add(s, x, 1.0, 0.0, en)
            return s

        return shared


class _LeastFar(FusedCost):
    """`least_rows`' two least: keys 0 and 1 with indices 2^24 + 1 and 7 (residuals 1 and 2; a wrong index 100)."""

    var_key = VarKey.ROBOT

    @property
    def residual_dim(self) -> int:
        return 2

    def compute_weighted_residual(self, var_values: VarValues, *args: Any, **kwargs: Any) -> wp.array:
        raise NotImplementedError("fused only")

    def get_item_count(self, state: RobotState, width: int) -> int:
        return 64  # (copies)

    def fused_args(self, state: RobotState, layout: FusedLayout) -> _KeptArgs:
        return _KeptArgs()

    def fused_static(self, state: RobotState, layout: FusedLayout) -> tuple:
        return ()

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        Row = wp.types.vector(length=layout.columns, dtype=wp.float32)

        def setup(p: _KeptArgs, k: Any) -> int:
            return 0

        def scan(p: _KeptArgs, k: Any, ctx: int, j: int):
            return float(j), wp.where(j == 0, 16777217, 7)

        def row(p: _KeptArgs, k: Any, ctx: int, i: int):
            return wp.where(i == 16777217, 1.0, wp.where(i == 7, 2.0, 100.0)), Row(), wp.where(i == 7, 1, 0)

        return layout.least_rows(setup, scan, row, 2, 2, _KeptArgs, static)


def _terms(robot: Robot, links: list, targets: wp.array, prev: RobotState, kinds: str) -> list:
    ts = []
    if "frame" in kinds:
        ts.append(
            FrameCost(
                robot,
                links[-1],
                wp.from_numpy(targets.numpy()[:, -1:], dtype=wp_vec7),
                position_weight=10.0,
                orientation_weight=1.0,
            )
        )
    elif "pose" in kinds:
        ts += [PositionCost(robot, links, wp.clone(targets), weight=10.0)]
        ts += [RotationCost(robot, links, wp.clone(targets), weight=1.0)]
    if "limit" in kinds:
        ts.append(PositionLimit(robot, weight=50.0))
    if "rest" in kinds:
        ts.append(ConfigurationCost(robot, rest_q="midrange", weight=0.05))
    if "smooth" in kinds:
        ts.append(SmoothnessCost(robot, prev_var=prev, weight=0.1, base_weight=0.1 if prev.has_floating_base else None))
    if "velocity" in kinds:
        ts.append(VelocityLimitCost(robot, dt=1.0 / 30.0, prev_state_var=prev, weight=1.0))
    if "selfcollision" in kinds:
        ts.append(SelfCollisionCost(robot, weight=1.0))
    if "scene" in kinds:
        sq = "scenesqrt" in kinds
        ts.append(
            SceneCollisionCost(
                robot,
                _scene(prev.has_floating_base),
                weight=100.0,
                margin=0.02,
                residual_mode="sqrt_abs" if sq else "abs",
                penalty="plain" if sq else "smooth",
            )
        )
    if "multiframe" in kinds:  # every link's frame
        ts.append(FrameCost(robot, links, wp.clone(targets), position_weight=10.0, orientation_weight=1.0))
    if "mesh" in kinds:  # an interaction mesh over the moving links and points about them
        from robokit.helpers.humanoid_retargeting import build_interaction_mesh_frame

        on = [i for i in range(robot.spec.num_links) if robot.spec.link_ancestor_actuated_joints_mask[i].any()][:20]
        P = robot.forward_kinematics_numpy(robot.spec.midrange_q[None].astype(np.float32))[0, on, :3]
        points = (P.mean(0) + 0.3 * np.random.default_rng(1).normal(size=(16, 3))).astype(np.float32)
        mesh = InteractionMeshCost(robot, np.array(on, np.int32), weight=1.5)
        mesh.set_frame(*build_interaction_mesh_frame(P, points, np.array([0, 0, 0, 1, 0, 0, 0], np.float32)))
        ts.append(mesh)
    if "second" in kinds:  # a second position term, on the first link
        ts.append(PositionCost(robot, links[:1], wp.from_numpy(targets.numpy()[:, :1], dtype=wp_vec7), weight=1.0))
    if "unfused" in kinds:  # a position term without device functions, on the first link
        target = wp.from_numpy(targets.numpy()[:, :1], dtype=wp_vec7)
        ts.append(_UnfusedPosition(robot, links[:1], target, weight=1.0))
    return ts


def _solve(
    cls: type, ccls: type, name: str, kinds: str, B: int, iters: int, mask: Optional[wp.array] = None
) -> Tuple[Optimizer, RobotState, np.ndarray]:
    robot, links, targets, state = _problem(name, B)
    st, prev = state(), state()
    if "clamp" in kinds:  # q at its limits, each step clamped: LMOptimizer holds an entry the descent pushes past one
        st.clamp_q_on_integrate = True
        st.clamp_q()
    cfg = ccls(fused=cls is not LMOptimizer, max_iter=iters, lm_lambda=1e-2, early_stopping_interval=0)
    opt = cls(_terms(robot, links, targets, prev, kinds), cfg, active_dof_mask=mask)
    _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
    return opt, st, costs.numpy()


def fused_matches_unfused(
    name: str,
    make_terms: Callable[[Robot, List[int], wp.array], list],
    B: int = 16,
    make_data: Optional[Callable[[Robot, List[int]], Dict[Any, Any]]] = None,
    lm_lambda: float = 1e-2,
) -> None:
    """`make_terms` (robot, links, targets) fuses in FusedLM, FusedGD and FusedLBFGS; LM and GD solve as unfused.

    Args:
        name: The robot's description name.
        make_terms: (robot, links, targets) to the terms.
        B: The batch size.
        make_data: (robot, links) to the zero-tangent variables the terms read beside the robot, fresh for each solve.
        lm_lambda: LM's initial damping (larger: its steps less sensitive to the sums' rounding).
    """
    robot, links, targets, state = _problem(name, B)

    def values(st: RobotState) -> VarValues:
        return VarValues({VarKey.ROBOT: st, **(make_data(robot, links) if make_data is not None else {})})

    cpu = wp.get_device().is_cpu  # (the CPU fuses LM alone: its rows' one step; `test_cpu_matches_lm` its loop)
    if not cpu:
        lbfgs = FusedLBFGS(make_terms(robot, links, targets), LBFGSOptimizerConfig(fused=True))
        lbfgs.reset_fused(values(state()))  # built, not run
        assert lbfgs.fused
    lm: Dict[str, Any] = {"lm_lambda": lm_lambda}
    gd: Dict[str, Any] = {"learning_rate": 2e-3, "gradient_clip": 10.0}
    for unfused, fused, ccls, fields, iters in (
        (LMOptimizer, FusedLM, LMOptimizerConfig, lm, 1),
        *(
            []
            if cpu
            else [(LMOptimizer, FusedLM, LMOptimizerConfig, lm, 10), (GDOptimizer, FusedGD, GDOptimizerConfig, gd, 20)]
        ),
    ):
        out = []
        for cls in (unfused, fused):
            st = state()
            cfg = ccls(fused=cls is fused, max_iter=iters, early_stopping_interval=0, **fields)
            opt = cls(make_terms(robot, links, targets), cfg)
            _, costs = opt.solve(values(st))
            out.append((opt, costs.numpy(), st.q.numpy()))
        (_, c_base, q_base), (fu, c_fu, q_fu) = out
        assert fu.fused
        if iters == 1:  # one step agrees to float32 rounding (its sums' order, amplified by the step)
            np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
            np.testing.assert_allclose(q_fu, q_base, atol=1e-3 * max(1.0, np.abs(q_base - state().q.numpy()).max()))
        else:  # over more, a problem at a kink (a hinge, a limit) may take another path, the batch not
            np.testing.assert_allclose(c_fu.mean(), c_base.mean(), rtol=1e-2, atol=1e-6)
            assert np.mean(np.abs(c_fu - c_base) <= 1e-2 * c_base + 1e-6) >= 0.9
            assert np.mean(np.abs(q_fu - q_base).max(1) <= 2e-2) >= 0.9


class TestFusedLM:
    @requires_cuda
    @pytest.mark.parametrize(
        ("name", "kinds"),
        [  # (each term at least once; panda's self-collision as `test_scene_collision`'s)
            ("panda", "pose limit second"),
            ("panda", "frame limit smooth"),
            ("g1", "frame rest"),
            ("h1", "pose limit smooth velocity"),
            ("g1", "pose limit smooth mesh"),
            ("h1", "pose limit scene selfcollision"),
        ],
    )
    def test_matches_lm(self, name: str, kinds: str):
        # the same iteration as LMOptimizer: one step agrees to float32 rounding, ten steps to the same costs
        for iters, atol in ((1, 1e-3), (10, 5e-2)):
            lm, s_lm, c_lm = _solve(LMOptimizer, LMOptimizerConfig, name, kinds, 37, iters)
            fu, s_fu, c_fu = _solve(FusedLM, LMOptimizerConfig, name, kinds, 37, iters)
            assert fu.fused
            np.testing.assert_allclose(c_fu, c_lm, rtol=1e-2, atol=1e-6)
            np.testing.assert_allclose(s_fu.q.numpy(), s_lm.q.numpy(), atol=atol)
            if iters == 1:
                np.testing.assert_array_equal(fu.accept_mask.numpy(), lm.accept_mask.numpy())
                np.testing.assert_allclose(fu.lm.numpy(), lm.lm.numpy())

    @pytest.mark.parametrize(
        ("name", "kinds"),
        [  # (rest as `TestFusedFrameVector`'s, panda's self-collision as `test_cpu_scene_collision`'s)
            ("g1", "pose limit smooth mesh"),
            ("h1", "pose limit scene selfcollision"),
            ("h1", "pose limit smooth velocity"),
            ("h1", "frame limit clamp"),
        ],
    )
    def test_cpu_matches_lm(self, name: str, kinds: str):
        # on the CPU, a problem a thread: the same iteration as LMOptimizer's
        with wp.ScopedDevice("cpu"):
            self.test_matches_lm(name, kinds)

    def test_cpu_scene_collision(self):
        with wp.ScopedDevice("cpu"):
            self.test_scene_collision("panda", "pose scenesqrt selfcollision")

    @pytest.mark.parametrize("device", ["cuda:0", "cpu"])
    def test_early_stopping_interval(self, device: str):
        # r = q, cost 0.2 after the first step: checked every second step, both take the second one, as unfused
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("FusedLM fuses on CUDA")
        with wp.ScopedDevice(device):
            robot = _robot("panda")
            out = []
            for cls in (LMOptimizer, FusedLM):
                st = robot.state(wp.array(np.full((1, robot.num_actuated_joints), 0.4, np.float32)))
                term = ConfigurationCost(robot, rest_q=np.zeros(robot.num_actuated_joints, np.float32))
                cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=10, lm_lambda=1.0, cost_tol=0.2)
                opt = cls([term], replace(cfg, early_stopping_interval=2))
                opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append(st.q.numpy())
            assert opt.fused
            assert not opt._step_launches
            assert np.all(out[0] < 0.15)  # (0.4, 0.2 after the first step)
            np.testing.assert_allclose(out[1], out[0], atol=1e-6)

    @pytest.mark.parametrize(
        ("device", "mode"), [("cuda:0", "none"), ("cuda:0", "iter"), ("cuda:0", "full"), ("cpu", "full")]
    )
    def test_early_stopping_batch(self, device: str, mode: str):
        # r = q from 0.4 and 0.8: the batch stops once all costs are at most 0.2 (two steps); a "full" graph never
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("FusedLM fuses on CUDA")
        with wp.ScopedDevice(device):
            robot = _robot("panda")
            n, out = robot.num_actuated_joints, []
            for cls in (LMOptimizer, FusedLM):
                st = robot.state(wp.array(np.repeat([[0.4], [0.8]], n, 1).astype(np.float32)))
                term = ConfigurationCost(robot, rest_q=np.zeros(n, np.float32))
                cfg = LMOptimizerConfig(max_iter=3, lm_lambda=1.0, cost_tol=0.2, cuda_graph_mode=mode)
                opt = cls([term], replace(cfg, fused=cls is FusedLM))
                opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append(st.q.numpy())
            assert opt.fused
            assert not opt._step_launches
            steps = 3 if mode == "full" and device != "cpu" else 2
            np.testing.assert_allclose(out[0][:, 0], np.array([0.4, 0.8]) / (6 if steps == 2 else 30), rtol=1e-4)
            np.testing.assert_allclose(out[1], out[0], rtol=1e-5)

    @requires_cuda
    @pytest.mark.parametrize("linear_solver", ["cg", "torch_cholesky"])
    def test_any_linear_solver(self, linear_solver: str):
        # fused LM solves its normal equations exactly, whatever `linear_solver` picks for the unfused solve
        robot, links, targets, state = _problem("panda", 37)
        out = []
        for solver in ("cholesky", linear_solver):
            st = state()
            cfg = LMOptimizerConfig(
                fused=True, max_iter=10, lm_lambda=1e-2, early_stopping_interval=0, linear_solver=solver
            )
            opt = cfg.build(_terms(robot, links, targets, st, "pose limit rest"), "cuda:0")
            out.append((opt, opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        (_, c_ch, q_ch), (opt, c, q) = out
        assert isinstance(opt, LMOptimizer)
        assert opt.fused
        np.testing.assert_array_equal(c, c_ch)
        np.testing.assert_array_equal(q, q_ch)
        for iters, callback in ((10, lambda *_: None), (0, None)):  # (LMOptimizer's iteration: its costs fused)
            st, ch = state(), state()
            cfg = LMOptimizerConfig(
                fused=True, max_iter=iters, lm_lambda=1e-2, early_stopping_interval=0, linear_solver=linear_solver
            )
            c = cfg.build(_terms(robot, links, targets, st, "pose limit rest"), "cuda:0").solve(
                VarValues({VarKey.ROBOT: st}), callback
            )[1]
            cfg = replace(cfg, linear_solver="cholesky")
            c_ch = cfg.build(_terms(robot, links, targets, ch, "pose limit rest"), "cuda:0").solve(
                VarValues({VarKey.ROBOT: ch}), callback
            )[1]
            np.testing.assert_allclose(c.numpy(), c_ch.numpy(), rtol=1e-5, atol=1e-7)
        for fused in (True, False):  # fused or not, CG keeps its CUDA graphs and Torch runs eagerly
            cfg = LMOptimizerConfig(linear_solver=linear_solver, cuda_graph_mode="iter", fused=fused)
            opt = cfg.build(_terms(robot, links, targets, state(), "pose limit rest"), "cuda:0")
            assert opt.config.cuda_graph_mode == ("iter" if linear_solver == "cg" else "none")

    @requires_cuda
    def test_launches_keep_structs(self):
        # a recorded launch keeps the structs (LM: and config) whose ids key it (a freed one's id, reused, would replay)
        lm, _, _ = _solve(FusedLM, LMOptimizerConfig, "panda", "pose limit rest", 4, 3)  # (one kernel)
        robot, links, targets, state = _problem("panda", 4)
        st, cfg = state(), GDOptimizerConfig(fused=True, max_iter=3, early_stopping_interval=0, learning_rate=2e-3)
        gd = FusedGD(_terms(robot, links, targets, st, "pose limit rest"), cfg)  # (its cost launches)
        gd.solve(VarValues({VarKey.ROBOT: st}))
        assert lm._fused._launches
        assert gd._fused._cost_launches
        assert all(k[:3] == (id(v[1]), id(v[2]), id(v[3])) for k, v in lm._fused._launches.items())
        assert all(k[4:6] == (id(v[1]), id(v[2])) for k, v in gd._fused._cost_launches.items())

    @requires_cuda
    def test_new_epilogue_runs(self):
        # another epilogue function on the same args and buffers runs: its recorded launch keyed by the function
        robot, links, targets, state = _problem("panda", 4)
        st = state()
        values, q0, marks = VarValues({VarKey.ROBOT: st}), wp.clone(st.q), _Marks()
        cfg = LMOptimizerConfig(fused=True, max_iter=3, lm_lambda=1e-2, early_stopping_interval=0)
        lm = FusedLM(_terms(robot, links, targets, st, "pose limit rest"), cfg)
        marks.marks, seen = wp.zeros(4, device="cuda:0"), []
        for f in (_marker(1.0), _marker(2.0)):  # (one key: kept apart by the functions themselves)
            st.q.assign(q0)
            values.invalidate()
            marks.marks.zero_()
            lm.epilogue = (f, marks)
            lm.solve(values)
            assert lm.fused
            seen.append(marks.marks.numpy())
        assert seen[0].any()
        np.testing.assert_array_equal(seen[1], 2 * seen[0])  # (the same steps, each marked by its own function)
        assert len(lm._fused._launches) == 2

    @requires_cuda
    @pytest.mark.parametrize("fused", [True, False])
    def test_graph_takes_new_settings(self, fused: bool):
        # an "iter" graph recorded uncapped, then the same var capped, then another epilogue: each recorded anew
        robot, links, targets, state = _problem("panda", 4)
        st, marks = state(), _Marks()
        values, q0, marks.marks = VarValues({VarKey.ROBOT: st}), st.q.numpy(), wp.zeros(4, device="cuda:0")
        cfg = LMOptimizerConfig(fused=fused, max_iter=3, lm_lambda=1e-2, early_stopping_interval=0)
        cfg = replace(cfg, cuda_graph_mode="iter")
        out, one, two = [], _marker(1.0), _marker(2.0)  # (one key: kept apart by the functions themselves)
        for solves in (((0.0, one), (0.01, one), (0.01, two)), ((0.01, two),)):
            lm = LMOptimizer(_terms(robot, links, targets, st, "pose limit rest"), cfg)
            for cap, f in solves:
                st.q.assign(q0)
                values.invalidate()
                marks.marks.zero_()
                st.max_joint_step, lm.epilogue = cap, (f, marks)
                lm.solve(values)
                out.append((st.q.numpy(), marks.marks.numpy()))
            assert lm.fused == fused
        (q_free, _), (q_cap, m_one), (q_two, m_two), (q_fresh, m_fresh) = out
        assert np.abs(q_free - q0).max() > 0.1
        assert np.abs(q_cap - q0).max() <= 3 * 0.01 + 1e-5
        np.testing.assert_allclose(q_cap, q_fresh, atol=1e-6)
        np.testing.assert_allclose(q_two, q_fresh, atol=1e-6)
        assert m_one.any()
        np.testing.assert_array_equal(m_two, 2 * m_one)  # (the same steps, each marked by its own function)
        np.testing.assert_array_equal(m_two, m_fresh)
        old, marks.marks = marks.marks, wp.zeros(4, device="cuda:0")  # the same epilogue, its args another array
        old.zero_()
        st.q.assign(q0)
        values.invalidate()
        lm.solve(values)
        np.testing.assert_array_equal(marks.marks.numpy(), m_fresh)  # (recorded anew: the new array marked)
        assert not old.numpy().any()
        buf = wp.zeros((4, 4), device="cuda:0")  # its row 0, then its column 0: their pointer and shape alike
        for column in (False, True):
            buf.zero_()
            st.q.assign(q0)
            values.invalidate()
            marks.marks = buf[:, 0] if column else buf[0]
            lm.solve(values)
            marked = buf.numpy().T if column else buf.numpy()
            np.testing.assert_array_equal(marked[0], m_fresh)  # (recorded anew: the column marked, by its strides)
            assert not marked[1:].any()

    @requires_cuda
    @pytest.mark.parametrize("fused", [True, False])
    def test_graph_epilogue_once(self, fused: bool):
        # a captured solve's epilogue runs once a step taken, as uncaptured (its capture's warmup takes none)
        robot, links, targets, state = _problem("panda", 4)
        marks, out = _Marks(), []
        marks.marks = wp.zeros(4, device="cuda:0")
        for mode in ("none", "iter", "full"):
            st = state()
            values, q0 = VarValues({VarKey.ROBOT: st}), wp.clone(st.q)
            cfg = LMOptimizerConfig(fused=fused, max_iter=3, lm_lambda=1e-2, early_stopping_interval=0)
            lm = LMOptimizer(_terms(robot, links, targets, st, "pose limit rest"), replace(cfg, cuda_graph_mode=mode))
            lm.epilogue = (_count, marks)
            for _ in range(2):  # (recorded, then replayed)
                st.q.assign(q0)
                values.invalidate()
                marks.marks.zero_()
                lm.solve(values)
                out.append(marks.marks.numpy())
            assert lm.fused == fused
        assert out[0].max() > 1
        for m in out[1:]:
            np.testing.assert_array_equal(m, out[0])

    @requires_cuda
    def test_split_graphs_recorded_anew_epilogue_once(self):
        # an eager term's propose and accept graphs, recorded anew for a cap: the warmup replays neither old one
        robot = _robot("panda")
        n, marks, out = robot.num_actuated_joints, _Marks(), []
        marks.marks = wp.zeros(2, device="cuda:0")
        for mode in ("none", "iter"):
            st = robot.state(wp.array(np.full((2, n), 0.5, np.float32), device="cuda:0"))
            values = VarValues({VarKey.ROBOT: st})
            cfg = LMOptimizerConfig(max_iter=3, lm_lambda=1.0, early_stopping_interval=0, cuda_graph_mode=mode)
            lm = LMOptimizer([_EagerConfiguration(robot, rest_q=np.zeros(n, np.float32))], cfg)
            lm.epilogue = (_count, marks)
            for cap in (0.0, 0.2, 0.2):  # (recorded, recorded anew, replayed)
                st.q.fill_(0.5)
                values.invalidate()
                marks.marks.zero_()
                st.max_joint_step = cap
                lm.solve(values)
                out.append(marks.marks.numpy())
            assert lm._stream_terms
            assert not lm.fused
        np.testing.assert_array_equal(out[0], 3.0)
        assert out[1].min() >= 1
        for m, expected in zip(out[3:], out[:3]):
            np.testing.assert_array_equal(m, expected)

    @requires_cuda
    def test_jtj_alone(self):
        # JᵀJ without Jᵀr (`gradient=None`) holds the rows' derivatives: as with it, and as unfused
        robot, links, targets, state = _problem("panda", 4)
        st = state()
        var, D, B = VarValues({VarKey.ROBOT: st}), st.tangent_dim, 4
        terms = [ConfigurationCost(robot, rest_q="midrange", weight=1.0), *_terms(robot, links, targets, st, "pose")]
        ev = FusedEvaluator(terms, wp.get_device("cuda:0"), "gauss_newton")
        ev.build(var)
        out = []
        for g in (None, wp.zeros((B, D))):
            c, H = wp.zeros(B), wp.zeros((B, D, D))
            ev.evaluate(var, c, g, H, zero=True)
            out.append((c.numpy(), H.numpy()))
        c0, H0, g0 = wp.zeros(B), wp.zeros((B, D, D)), wp.zeros((B, D, 1))
        for t in terms:
            t.accumulate_normal_equations(var, costs=c0, JtJ=H0, Jtr=g0)
        assert np.abs(out[0][1]).max() > 1.0  # (the configuration rows' identity at least)
        np.testing.assert_allclose(out[0][1], out[1][1], rtol=1e-6)
        np.testing.assert_allclose(out[0][1], H0.numpy(), atol=1e-4 * np.abs(H0.numpy()).max())
        np.testing.assert_allclose(out[0][0], c0.numpy(), rtol=1e-5)
        gd = FusedEvaluator(terms, ev.device, "gradient")  # (its sums hold no JᵀJ)
        gd.build(var)
        with pytest.raises(ValueError, match="no JᵀJ"):
            gd.evaluate(var, wp.zeros(B), None, wp.zeros((B, D, D)), zero=True)

    @requires_cuda
    def test_cg_dense(self):
        # CG past one kernel without a sparse rows' pattern: the fused JᵀJ dense (every column as ELL), as LM's CG on J
        class _DenseLM(LMOptimizer):
            def _build_launches(self, var: VarValues) -> None:
                super()._build_launches(var)
                self._jtj_ell, self._jtj_assembly = None, None  # (as LMOptimizer leaves them for dense terms)

        robot, B, frames = _robot("panda"), 2, 3
        n, names = robot.spec.num_actuated_joints, robot.spec.link_names
        links = [names.index(x) for x in ("panda_link8", "panda_link4")]
        q = (robot.spec.midrange_q + 0.3 * np.random.default_rng(3).normal(size=(B, frames, n))).astype(np.float32)
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, n)).reshape(B, frames, -1, 7)[:, :, links, :3]
        out = []
        for cls in (LMOptimizer, _DenseLM):
            terms = [TrajectoryPositionCost(robot, links, T.astype(np.float32), weight=3.0)]
            terms.append(TrajectorySmoothnessCost(robot, frames, weight=0.5, order=1))
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
            cfg = LMOptimizerConfig(
                fused=cls is _DenseLM, max_iter=5, lm_lambda=1e-2, early_stopping_interval=0, linear_solver="cg"
            )
            opt = cls(terms, cfg)
            out.append(opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy())
        assert opt.fused
        assert opt._step_launches
        assert opt._jtj_ell[0] == frames * n
        np.testing.assert_allclose(out[1], out[0], rtol=1e-3, atol=1e-6)

    @requires_cuda
    @pytest.mark.parametrize(
        ("name", "kinds"), [("panda", "pose limit scene"), ("panda", "pose scenesqrt selfcollision")]
    )
    def test_scene_collision(self, name: str, kinds: str):
        # spheres vs boxes, a sphere, floor: LM's gradient (step -g/λ, high λ) and solve; per problem float32 may differ
        for lam, iters in ((1e6, 1), (1e-2, 10)):
            out = []
            for cls, ccls in ((LMOptimizer, LMOptimizerConfig), (FusedLM, LMOptimizerConfig)):
                robot, links, targets, state = _problem(name, 37)
                st, prev = state(), state()
                cfg = ccls(fused=cls is FusedLM, max_iter=iters, lm_lambda=lam, early_stopping_interval=0)
                opt = cls(_terms(robot, links, targets, prev, kinds), cfg)
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, costs.numpy(), st.q.numpy() - prev.q.numpy()))  # the steps taken
            (_lm, c_lm, d_lm), (fu, c_fu, d_fu) = out
            assert fu.fused
            if lam > 1.0:
                np.testing.assert_allclose(c_fu, c_lm, rtol=2e-4)  # sqrt penalties near the margin magnify rounding
                np.testing.assert_allclose(d_fu, d_lm, atol=2e-3 * np.abs(d_lm).max())
            else:
                assert c_fu.mean() <= 1.02 * c_lm.mean()  # as good on average, or better

    @requires_cuda
    def test_unfused_terms(self):
        # a term without device functions: fusing raises, saying why
        with pytest.raises(ValueError, match="not every term"):
            _solve(FusedLM, LMOptimizerConfig, "panda", "pose limit unfused", 16, 5)

    @requires_cuda
    @pytest.mark.parametrize("frames", [4, 31])  # its band in shared memory; past it, in global memory
    def test_band_floating_base(self, frames: int):
        # a floating-base trajectory: each frame's base entries band rows beside its joints' (some masked), as LM
        robot, B = _robot("h1"), 2
        n, names = robot.spec.num_actuated_joints, robot.spec.link_names
        links = [names.index(x) for x in ("left_ankle_link", "right_elbow_link")]
        rng, lim = np.random.default_rng(7), robot.spec.actuated_joint_limits
        q = (lim.mean(1) + 0.3 * rng.normal(size=(B, frames, n))).astype(np.float32)
        axis = 0.2 * rng.normal(size=(B, frames, 3))  # rotated bases (fast math loosens the SE(3) log at none)
        angle = np.linalg.norm(axis, axis=-1, keepdims=True)
        xyz = np.array([0.0, 0.0, 0.8]) + 0.05 * rng.normal(size=(B, frames, 3))
        base = np.concatenate([xyz, np.cos(angle / 2), np.sin(angle / 2) * axis / angle], -1).astype(np.float32)
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, n), base.reshape(-1, 7)).reshape(B, frames, -1, 7)
        box = np.eye(4, dtype=np.float32)[None]
        box[:, :3, 3] = (0.1, 0.0, 0.9)
        scene = WarpScene(1, "cuda:0").add("box", [[0.1, 0.3, 0.2]], poses=wp.array(box, dtype=wp.mat44))
        mask = np.ones(frames * (6 + n), np.float32)
        mask[[3, 6 + n + 7]] = 0.0  # frame 0's base rotation about x, frame 1's joint 1
        out = []
        for cls, iters, lam in ((LMOptimizer, 1, 1.0), (FusedLM, 1, 1.0), (LMOptimizer, 10, 1e-2), (FusedLM, 10, 1e-2)):
            terms = [
                TrajectoryPositionCost(robot, links, T[:, :, links, :3].astype(np.float32), weight=3.0),
                TrajectorySmoothnessCost(robot, frames, weight=0.5, order=2),
                TrajectorySmoothnessCost(robot, frames, weight=0.0, base_weight=np.array([10.0] * 3 + [5.0] * 3)),
                TrajectoryLimitCost(robot, frames, 1, -0.2, 0.2, weight=2.0, dt=0.5),
                TrajectoryCollisionCost(robot, scene, frames, weight=5.0, margin=0.05),
            ]
            for t in terms:
                t.init_buffers("cuda:0")
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32), T_world_base=wp.from_numpy(base, dtype=wp_vec7))
            cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=iters, lm_lambda=lam, early_stopping_interval=0)
            opt = cls(terms, cfg, active_dof_mask=wp.from_numpy(mask, dtype=wp.float32))
            costs = opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy()
            out.append((costs, st.q.numpy() - q, st.T_world_base.numpy() - base))
            assert cls is LMOptimizer or opt.fused
            assert (
                cls is LMOptimizer or frames > 4 or opt._fused._problem_threads > opt._fused._width
            )  # (4: copies, a block each)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=3e-5 * np.abs(out[0][1]).max())  # one step: as LM's
        np.testing.assert_allclose(out[1][2], out[0][2], atol=3e-5 * np.abs(out[0][2]).max())
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(out[3][0], out[2][0], rtol=1e-3, atol=1e-6)  # ten: the same costs

    @requires_cuda
    def test_band_shared_copies(self):
        # a warp's trajectory: its copies share a block, their band shares summed into LMOptimizer's band solve, as LM
        robot, B, frames = _robot("panda"), 2, 2
        n, names, lim = robot.spec.num_actuated_joints, robot.spec.link_names, robot.spec.actuated_joint_limits
        links = [names.index(x) for x in ("panda_link8", "panda_link4", "panda_link6")]
        q = (robot.spec.midrange_q + 0.3 * np.random.default_rng(5).normal(size=(B, frames, n))).astype(np.float32)
        q = np.clip(q, lim[:, 0], lim[:, 1]).astype(np.float32)
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, n)).reshape(B, frames, -1, 7)[:, :, links, :3]
        box = np.eye(4, dtype=np.float32)[None]
        box[:, :3, 3] = (0.4, 0.0, 0.5)
        scene = WarpScene(1, "cuda:0").add("box", [[0.1, 0.3, 0.2]], poses=wp.array(box, dtype=wp.mat44))
        out = []
        for cls, iters in ((LMOptimizer, 1), (FusedLM, 1), (LMOptimizer, 10), (FusedLM, 10)):
            terms = [
                TrajectoryPositionCost(robot, links, T.astype(np.float32), weight=3.0),
                TrajectorySmoothnessCost(robot, frames, weight=0.5, order=1),
                TrajectoryCollisionCost(robot, scene, frames, weight=5.0, margin=0.1),
            ]
            for t in terms:
                t.init_buffers("cuda:0")
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
            cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=iters, lm_lambda=1e-2, early_stopping_interval=0)
            opt = cls(terms, cfg)
            costs = opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy()
            out.append((costs, st.q.numpy() - q))
            if cls is FusedLM:
                assert opt.fused
                assert opt._fused._width <= 32 < opt._fused._problem_threads
                assert opt._step_launches
        np.testing.assert_allclose(out[1][1], out[0][1], atol=3e-5 * np.abs(out[0][1]).max())  # one step: as LM's
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(out[3][0], out[2][0], rtol=1e-3, atol=1e-6)  # ten: the same costs

    @requires_cuda
    def test_cholesky64_unfused(self):
        # float64 normal equations (`cholesky64`) don't fuse: "auto" solves unfused, as LMOptimizer; fused=True raises
        robot, links, targets, state = _problem("panda", 4)
        out = []
        for fused in (False, "auto"):
            st = state()
            cfg = LMOptimizerConfig(fused=fused, linear_solver="cholesky64", max_iter=5, early_stopping_interval=0)
            opt = LMOptimizer(_terms(robot, links, targets, st, "pose limit"), cfg)
            out.append(opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy())
            assert not opt.fused
        np.testing.assert_allclose(out[1], out[0], rtol=1e-6)
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (2, 2, 1))  # a trajectory: its fused step launches'
        opt = LMOptimizer([TrajectorySmoothnessCost(robot, 2, weight=0.5)], replace(cfg, fused=True))
        with pytest.raises(FusionError, match="cholesky64"):
            opt.solve(VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))}))

    @requires_cuda
    def test_contacts(self):
        # trajectory contacts (points, segments, a local offset, a masked one; h1 on a floating base), smoothed: as LM
        robot, B, F = _robot("h1"), 2, 6
        n, names = robot.spec.num_actuated_joints, robot.spec.link_names
        links, rng, lim = [len(names) - 1, len(names) - 3], np.random.default_rng(3), robot.spec.actuated_joint_limits
        q = (lim.mean(1) + 0.3 * rng.normal(size=(B, F, n))).astype(np.float32)
        base = np.tile(np.array([0, 0, 0.8, 1, 0, 0, 0], np.float32), (B, F, 1))
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, n), base.reshape(-1, 7)).reshape(B, F, -1, 7)
        points, axes, mask = (
            T[:, :, links, :3].astype(np.float32),
            np.zeros((B, F, 2, 3), np.float32),
            np.ones((B, F, 2)),
        )
        axes[:, ::2, 0, 0], mask[0, 1, 1] = 0.1, 0
        box = np.eye(4, dtype=np.float32)[None]
        box[:, :3, 3] = (0.4, 0.0, 0.5)
        scene = WarpScene(1, "cuda:0").add("box", [[0.1, 0.3, 0.2]], poses=wp.array(box, dtype=wp.mat44))
        out = []
        for cls, iters in ((LMOptimizer, 1), (FusedLM, 1), (LMOptimizer, 10), (FusedLM, 10)):
            contact = TrajectoryContactCost(
                robot, points, np.tile(links, (F, 1)), mask > 0, 0.01, 3.0, np.full((F, 2, 3), 0.02)
            )
            positions = TrajectoryPositionCost(robot, links, T[:, :, links, :3].astype(np.float32), weight=0.5)
            spheres = TrajectoryCollisionCost(robot, scene, F, weight=5.0, margin=0.05)  # (its spheres: copies)
            terms = [contact, TrajectorySmoothnessCost(robot, F, weight=0.5, order=2), positions, spheres]
            for t in terms:
                t.init_buffers("cuda:0")
            contact.set_contacts(wp.array(points), wp.array(mask > 0, dtype=wp.bool), contact_axes=wp.array(axes))
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32), T_world_base=wp.from_numpy(base, dtype=wp_vec7))
            opt = cls(
                terms,
                LMOptimizerConfig(
                    fused=cls is FusedLM,
                    max_iter=iters,
                    lm_lambda=1.0 if iters == 1 else 1e-2,
                    early_stopping_interval=0,
                ),
            )
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy() - q))
            assert cls is LMOptimizer or opt.fused
            assert cls is LMOptimizer or opt._fused._problem_threads > opt._fused._width  # (copies, a block each)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-5 * np.abs(out[0][1]).max())  # one step: as LM's
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(out[3][0], out[2][0], rtol=1e-3, atol=1e-6)  # ten: the same costs

    @requires_cuda
    def test_past_a_warp(self):
        # a problem past a warp (a 128-entry vector): LMOptimizer's launches, the terms' JᵀJ, Jᵀr and cost in one kernel
        x = np.random.default_rng(0).normal(size=(4, 128)).astype(np.float32)
        costs = []
        for cls, ccls in ((LMOptimizer, LMOptimizerConfig), (FusedLM, LMOptimizerConfig)):
            term = ConfigurationCost(rest_q=np.zeros(128, np.float32), weight=1.0, var_key=VarKey.QPOS_OFFSET)
            opt = cls([term], ccls(fused=cls is FusedLM, max_iter=5))
            costs.append(opt.solve(VarValues({VarKey.QPOS_OFFSET: VectorVar(wp.array(x))}))[1].numpy())
        assert opt.fused
        assert opt._step_launches
        np.testing.assert_allclose(costs[1], costs[0], rtol=1e-5, atol=1e-9)

    @requires_cuda
    def test_active_dof_mask(self):
        # frozen tangent dims stay put, as in LMOptimizer
        name, mask = "g1", np.ones(6 + 29, np.float32)
        mask[[0, 1, 5, 6 + 3, 6 + 15]] = 0.0
        mask_wp = wp.from_numpy(mask, dtype=wp.float32)
        _, s0, _ = _solve(FusedLM, LMOptimizerConfig, name, "pose limit", 16, 0)
        fu, s_fu, c_fu = _solve(FusedLM, LMOptimizerConfig, name, "pose limit", 16, 5, mask_wp)
        _, _s_lm, c_lm = _solve(LMOptimizer, LMOptimizerConfig, name, "pose limit", 16, 5, mask_wp)
        assert fu.fused
        np.testing.assert_array_equal(s_fu.q.numpy()[:, [3, 15]], s0.q.numpy()[:, [3, 15]])
        np.testing.assert_array_equal(s_fu.T_world_base.numpy()[:, :2], s0.T_world_base.numpy()[:, :2])
        np.testing.assert_allclose(c_fu, c_lm, rtol=1e-2, atol=1e-6)

    @requires_cuda
    def test_clamped_steps(self):
        # narrowed limits: LM holds the joints it pushes past them and caps steps (`max_joint_step`); FusedLM matches
        for iters in (1, 10):
            out = []
            for cls, ccls in ((LMOptimizer, LMOptimizerConfig), (FusedLM, LMOptimizerConfig)):
                robot, links, targets, state = _problem("g1", 37)
                lim = robot.spec.actuated_joint_limits
                lo, hi = (lim.mean(1)[:, None] + 0.25 * (lim[:, 1] - lim[:, 0])[:, None] * [-1, 1]).T
                lims = np.stack([lo, hi], 1).astype(np.float32)
                st = state()
                q0 = np.clip(st.q.numpy(), lims[:, 0], lims[:, 1])  # half start at a limit
                st.q.assign(q0)
                st.clamp_q_on_integrate = True
                st.clamp_q_limits = wp.from_numpy(lims, dtype=wp.float32)
                st.max_joint_step = 0.1
                opt = cls(
                    _terms(robot, links, targets, st, "pose"),
                    ccls(fused=cls is FusedLM, max_iter=iters, early_stopping_interval=0),
                )
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, st.q.numpy(), costs.numpy()))
            (_lm, q_lm, c_lm), (fu, q_fu, c_fu) = out
            assert fu.fused
            if iters == 1:  # one step agrees; over ten, a hold decision can flip on rounding, so the costs on average
                np.testing.assert_allclose(c_fu, c_lm, rtol=1e-2, atol=1e-6)
                np.testing.assert_allclose(q_fu, q_lm, atol=3e-3)
            else:
                assert abs(c_fu.mean() / c_lm.mean() - 1.0) < 0.02
            assert np.all((q_fu >= lims[:, 0]) & (q_fu <= lims[:, 1]))
            assert np.mean((q_fu == lims[:, 0]) | (q_fu == lims[:, 1])) > 0.1  # many joints end at a limit
            assert np.abs(q_fu - q0).max() <= 0.1 * iters + 1e-5

    @requires_cuda
    def test_clamped_after_unclamped(self):
        # built unclamped (one kernel), a clamped solve holds the joints it pushes past their limits as LM, then back
        robot, links, targets, state = _problem("panda", 37)
        lim = robot.spec.actuated_joint_limits
        lo, hi = (lim.mean(1)[:, None] + 0.25 * (lim[:, 1] - lim[:, 0])[:, None] * [-1, 1]).T
        lims = wp.from_numpy(np.stack([lo, hi], 1).astype(np.float32), dtype=wp.float32)

        def solve(opt: LMOptimizer, clamp: bool) -> np.ndarray:
            st = state()
            if clamp:  # half start at a limit
                st.clamp_q_on_integrate, st.clamp_q_limits = True, lims
                st.clamp_q()
            opt.solve(VarValues({VarKey.ROBOT: st}))
            return st.q.numpy()

        cfg = LMOptimizerConfig(max_iter=1, lm_lambda=1e-2, early_stopping_interval=0)
        fu = FusedLM(_terms(robot, links, targets, state(), "pose"), replace(cfg, fused=True))
        free = solve(fu, False)
        assert not fu._step_launches
        held = solve(LMOptimizer(_terms(robot, links, targets, state(), "pose"), cfg), True)
        np.testing.assert_allclose(solve(fu, True), held, atol=3e-3)
        assert fu._step_launches
        np.testing.assert_allclose(solve(fu, False), free, atol=1e-6)
        assert not fu._step_launches

    @requires_cuda
    def test_population_scores(self):
        # a population scored by the fused cost kernel keeps the winners the unfused terms' costs pick
        robot, links, targets, state = _problem("panda", 8)
        instance_targets = wp.from_numpy(targets.numpy()[:2], dtype=wp_vec7)  # 2 instances of 4 candidates
        best = []
        for fused in (False, True):
            terms = _terms(robot, links, instance_targets, state(), "pose limit")
            stages = [Stage(3, 4, LMOptimizerConfig(lm_lambda=1e-2, fused=fused)), Stage(3, 2), Stage(0, 1)]
            solver = PopulationSolver([terms], PopulationSolverConfig(stages=stages), "cuda:0")
            solver.solve(VarValues({VarKey.ROBOT: state()}))
            best.append(solver.best_costs.numpy())
        assert isinstance(solver._optimizers[0], LMOptimizer)
        assert solver._optimizers[0].fused
        np.testing.assert_allclose(best[1], best[0], rtol=1e-3, atol=1e-6)

    @requires_cuda
    def test_new_targets(self):
        # the terms' arrays are read where they are: targets set after a solve, as a fresh optimizer on them
        robot, links, targets, state = _problem("panda", 8)
        moved = wp.from_numpy(targets.numpy() + np.array([0.02, 0.0, -0.01, 0, 0, 0, 0], np.float32), dtype=wp_vec7)
        cfg = LMOptimizerConfig(fused=True, max_iter=3, early_stopping_interval=0)
        opt = FusedLM(_terms(robot, links, targets, state(), "pose"), cfg)
        opt.solve(VarValues({VarKey.ROBOT: state()}))
        for t in opt.terms:
            t.set_target(moved)
        st, ref = state(), state()
        _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
        _, c_ref = FusedLM(_terms(robot, links, moved, state(), "pose"), cfg).solve(VarValues({VarKey.ROBOT: ref}))
        np.testing.assert_allclose(costs.numpy(), c_ref.numpy(), rtol=1e-6)
        np.testing.assert_allclose(st.q.numpy(), ref.q.numpy(), atol=1e-6)

    @requires_cuda
    def test_step_api(self):
        # reset + step, as PopulationSolver drives an optimizer, matches solve
        robot, links, targets, state = _problem("panda", 5)
        st = state()
        var = VarValues({VarKey.ROBOT: st})
        opt = FusedLM(
            _terms(robot, links, targets, st, "pose limit"), LMOptimizerConfig(fused=True, max_iter=4, lm_lambda=1e-2)
        )
        opt.reset(var)
        for _ in range(4):
            opt.step(var)
        _, s_ref, c_ref = _solve(FusedLM, LMOptimizerConfig, "panda", "pose limit", 5, 4)
        np.testing.assert_allclose(opt.costs.numpy(), c_ref, rtol=1e-6)
        np.testing.assert_allclose(st.q.numpy(), s_ref.q.numpy(), atol=1e-6)


# kind: (unfused, its config, fused, its config, config fields)
_FIRST_ORDER = {
    "gd": (GDOptimizer, GDOptimizerConfig, FusedGD, GDOptimizerConfig, {"learning_rate": 2e-3, "gradient_clip": 10.0}),
    "adam": (
        GDOptimizer,
        GDOptimizerConfig,
        FusedGD,
        GDOptimizerConfig,
        {"learning_rate": 2e-2, "optimizer_type": "adam"},
    ),
    "lbfgs": (LBFGSOptimizer, LBFGSOptimizerConfig, FusedLBFGS, LBFGSOptimizerConfig, {}),
    "wolfe": (  # the motion-plan presets' approx Wolfe (LBFGSOptimizer folds trial gradients from analytic ones)
        LBFGSOptimizer,
        LBFGSOptimizerConfig,
        FusedLBFGS,
        LBFGSOptimizerConfig,
        {
            "line_search": "approx_wolfe",
            "line_search_alphas": (0.3, 1.0),
            "h0_scale": 0.01,
            "wolfe_c1": 1e-5,
            "fold_line_search_gradient": True,
            "gradient_mode": "analytic_gradient",
        },
    ),
}


def _solve_first_order(
    kind: str, fused: bool, name: str, kinds: str, B: int, iters: int, mask: Optional[wp.array] = None
) -> Tuple[Optimizer, RobotState, np.ndarray]:
    base, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER[kind]
    cls, ccls = (fu, fu_cfg) if fused else (base, base_cfg)
    robot, links, targets, state = _problem(name, B)
    st, prev = state(), state()
    cfg = ccls(fused=fused, max_iter=iters, early_stopping_interval=0, **fields)  # (the unfused side unfused)
    opt = cls(_terms(robot, links, targets, prev, kinds), cfg, active_dof_mask=mask)
    _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
    return opt, st, costs.numpy()


_team_policy = cuda_backend.CUDAFusedBackend.team_policy


def _one_copy(self: Any, *args: Any, **kwargs: Any) -> TeamPolicy:
    """`CUDAFusedBackend.team_policy` with one copy a problem: its T lanes."""
    return _team_policy(self, *args, **{**kwargs, "one_copy": True})


class TestFusedProblemThreads:
    @requires_cuda
    @pytest.mark.parametrize(
        ("kind", "name", "kinds"),
        [(k, *c) for k in ("lm", "lbfgs") for c in (("panda", "pose limit scene"), ("h1", "pose limit selfcollision"))]
        + [("lm", "g1", "multiframe mesh rest")],
    )
    def test_matches_width(self, kind: str, name: str, kinds: str, monkeypatch: pytest.MonkeyPatch):
        # a few problems on more threads than their width (spheres, pairs, frames, vertices) step as on their width
        for iters, atol in ((1, 1e-3), (10, 5e-2)):
            out = []
            for copies in (False, True):
                if not copies:  # its threads alone: one copy
                    monkeypatch.setattr(cuda_backend.CUDAFusedBackend, "team_policy", _one_copy)
                else:
                    monkeypatch.undo()
                if kind == "lm":
                    fu, st, costs = _solve(FusedLM, LMOptimizerConfig, name, kinds, 3, iters)
                else:
                    fu, st, costs = _solve_first_order(kind, True, name, kinds, 3, iters)
                out.append((fu._fused._problem_threads // fu._fused._width, costs, st.q.numpy()))
            (n1, c1, q1), (n, c, q) = out
            assert n1 == 1
            assert n > 1
            np.testing.assert_allclose(c, c1, rtol=1e-2 if iters > 1 else 1e-3, atol=1e-6)
            np.testing.assert_allclose(q, q1, atol=atol)

    @requires_cuda
    def test_own_shares_on_copies(self):
        # `own(2)` on four copies: the last two hold no share, so four unit rows an entry add four, not six
        x = wp.zeros((2, 2), device="cuda:0")
        values = VarValues.from_var(VectorVar(x), VarKey.ROBOT)
        opt = FusedLM([_UnitRows(VarKey.ROBOT, "add")], LMOptimizerConfig(fused=True))
        opt.reset_fused(values)
        assert opt._fused._problem_threads // opt._fused._width == 4
        costs = wp.zeros(2, device="cuda:0")
        opt._fused.evaluate(values, costs, None)
        np.testing.assert_array_equal(costs.numpy(), [4.0, 4.0])  # (½ ‖r‖²: eight unit rows)

    @requires_cuda
    def test_quadratic_entries_on(self):
        # `add_quadratic`'s entry overloads add only where `own(2)`'s entry is on: not a padded lane, a copy past two
        x = wp.zeros((2, 3), device="cuda:0")
        values = VarValues.from_var(VectorVar(x), VarKey.ROBOT)
        opt = FusedLM([_UnitRows(VarKey.ROBOT, "quadratic")], LMOptimizerConfig(fused=True))
        opt.reset_fused(values)
        assert (opt._fused._width, opt._fused._problem_threads) == (4, 16)  # (a padded lane, four copies)
        costs, g, H = (
            wp.zeros(2, device="cuda:0"),
            wp.zeros((2, 3), device="cuda:0"),
            wp.zeros((2, 3, 3), device="cuda:0"),
        )
        opt._fused.evaluate(values, costs, g, H, zero=True)
        np.testing.assert_array_equal(costs.numpy(), [6.0, 6.0])  # (½ ‖r‖²: twelve unit rows)
        np.testing.assert_array_equal(g.numpy(), np.full((2, 3), 8.0))  # (its derivatives twice: entry and element)
        np.testing.assert_array_equal(H.numpy(), np.broadcast_to(8.0 * np.eye(3), (2, 3, 3)))

    @requires_cuda
    @pytest.mark.parametrize(("name", "kinds"), [("panda", "pose limit scene"), ("h1", "pose limit selfcollision")])
    def test_lm_copies_match_lm(self, name: str, kinds: str):
        # dense LM on copies past a warp (a block's), one copy storing the factor they all read: as LMOptimizer
        for iters in (1, 10):
            _, _, c_lm = _solve(LMOptimizer, LMOptimizerConfig, name, kinds, 3, iters)
            fu, _, c_fu = _solve(FusedLM, LMOptimizerConfig, name, kinds, 3, iters)
            assert fu._entry_band is None  # (dense, in one kernel)
            assert not fu._step_launches
            assert fu._fused._problem_threads > 32
            np.testing.assert_allclose(c_fu, c_lm, rtol=1e-3 if iters == 1 else 1e-2, atol=1e-6)

    @requires_cuda
    def test_trajectory_copies(self, monkeypatch: pytest.MonkeyPatch):
        # a trajectory on copies of its threads, a block each (its spheres, pairs and links strided) steps as on one
        robot, frames, B = _robot("panda"), 15, 2
        rng, lim, mid = np.random.default_rng(2), robot.spec.actuated_joint_limits, robot.spec.midrange_q
        q = (mid + rng.normal(0, 0.15, (B, frames, len(mid))) * np.linspace(1, 3, frames)[:, None]).astype(np.float32)
        q[..., 3] = lim[3, 0] + 0.05  # elbow folded: the hand near the base
        q = np.clip(q, lim[:, 0], lim[:, 1]).astype(np.float32)
        names = robot.spec.link_names
        hand, links = (
            names.index("panda_link8"),
            [names.index(n) for n in ("panda_link8", "panda_link4", "panda_link6")],
        )
        T = robot.forward_kinematics_numpy(q.reshape(B * frames, -1) + 0.1).reshape(B, frames, -1, 7)
        boxes = np.tile(np.eye(4, dtype=np.float32), (2, 1, 1))
        boxes[:, :3, 3] = T[0, frames // 2, [names.index("panda_link6"), names.index("panda_link3")], :3] + 0.03
        scene = WarpScene(1, "cuda:0").add(
            "box", np.full((2, 3), 0.06), poses=wp.array(boxes, dtype=wp.mat44, device="cuda:0")
        )
        points, goal = T[:, :, links, :3].astype(np.float32), T[:, -1, hand].astype(np.float32)
        five = [names.index(f"panda_link{i}") for i in (2, 3, 4, 6, 7)]  # 10 pairs: more than a frame's 8 threads
        many, pairs = T[:, :, five, :3].astype(np.float32), [[i, j] for i in range(5) for j in range(i + 1, 5)]
        goal[:, :3] += 0.05
        timing, target = TimingVar.full(B, 0.1, "cuda:0"), wp.from_numpy(goal, dtype=wp_vec7)
        cls, ccls, fields = _FIRST_ORDER["lbfgs"][2:]  # (its gradient kernel GD's, and its trials')

        def terms() -> list:
            ts = [
                TrajectoryCost(FrameCost(robot, hand, target, position_weight=10.0), frames, frame_indices=[-1]),
                TrajectoryCollisionCost(robot, scene, frames, 5.0, 0.03, penalty="plain"),
                TrajectoryCollisionCost(robot, scene, frames, 5.0, 0.01, sweep_steps=4, speed_dt=timing.dt),
                TrajectorySelfCollisionCost(robot, frames, 50.0, 0.05, "squared"),
                TrajectorySelfCollisionCost(robot, frames, 30.0, 0.05, "max_linear"),
                TrajectoryPositionCost(robot, links, points, weight=2.0),
                TrajectoryRetargetingCost(robot, points, links, [0, 1, 2], [[0, 1], [1, 2], [0, 2]], angle_weight=2.0),
                TrajectoryRetargetingCost(robot, many, five, list(range(5)), pairs, angle_weight=0.5),  # past a frame's
            ]
            for t in ts:
                t.init_buffers("cuda:0")
            return ts

        out = []
        for copies in (False, True):
            if not copies:  # its threads alone: one copy
                monkeypatch.setattr(cuda_backend.CUDAFusedBackend, "team_policy", _one_copy)
            else:
                monkeypatch.undo()
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
            var = VarValues({VarKey.ROBOT: st, VarKey.TIMING: timing})
            opt = cls(terms(), ccls(fused=True, max_iter=3, early_stopping_interval=0, **fields))
            opt.reset_fused(var)
            assert opt.fused
            c0, g0 = wp.zeros(B), wp.zeros((B, st.tangent_dim))
            opt._fused.evaluate(var, c0, g0)  # at q: the sums in another order alone
            costs = opt.solve(var)[1].numpy()
            out.append(
                (opt._fused._problem_threads // opt._fused._width, c0.numpy(), g0.numpy(), costs, st.q.numpy() - q)
            )
        (n1, c1, g1, k1, dq1), (n, c, g, k, dq) = out
        assert n1 == 1
        assert n > 1
        np.testing.assert_allclose(c, c1, rtol=1e-5)
        np.testing.assert_allclose(g, g1, atol=1e-5 * np.abs(g1).max())
        np.testing.assert_allclose(k, k1, rtol=1e-3)  # steps (the sums' rounding amplified)
        np.testing.assert_allclose(dq, dq1, atol=5e-3 * np.abs(dq1).max())

    @requires_cuda
    @pytest.mark.parametrize("term", ["swept", "speed", "self"])
    def test_trajectory_windows(self, term: str):
        # over windows and their halos, as unfused: swept rows, and self-collision posed by a frame's copies
        robot, F, B = _robot("panda"), 41, 2
        mid, link6 = robot.spec.midrange_q, robot.spec.link_names.index("panda_link6")
        q = (mid + np.cumsum(np.random.default_rng(3).normal(0, 0.05, (B, F, len(mid))), axis=1)).astype(np.float32)
        lim = robot.spec.actuated_joint_limits
        if term == "self":  # the elbow folded: the hand near the base
            q[..., 3] = lim[3, 0] + np.linspace(0.02, 0.3, F)
        q = np.clip(q, lim[:, 0], lim[:, 1]).astype(np.float32)
        T = robot.forward_kinematics_numpy(q.reshape(B * F, -1)).reshape(B, F, -1, 7)
        boxes = np.tile(np.eye(4, dtype=np.float32), (7, 1, 1))  # turned: three near the arm, four far (culled)
        boxes[:, :2, :2] = [[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]]
        boxes[:3, :3, 3] = T[0, [10, 20, 30], link6, :3]
        boxes[3:, :3, 3] = T[0, [5, 15, 25, 35], link6, :3] + [0.0, 0.0, 1.0]
        poses = wp.array(boxes, dtype=wp.mat44, device="cuda:0")
        scene = WarpScene(1, "cuda:0").add("box", np.full((7, 3), 0.05), poses=poses)
        timing = TimingVar.full(B, 0.1, "cuda:0")  # (speed: the speed-scaled swept cost)
        terms = [
            TrajectoryCollisionCost(robot, scene, F, 5.0, 0.02, sweep_steps=4, penalty="smooth")
            if term == "swept"
            else TrajectoryCollisionCost(robot, scene, F, 5.0, 0.02, sweep_steps=4, speed_dt=timing.dt)
            if term == "speed"
            else TrajectorySelfCollisionCost(robot, F, 30.0, 0.05, "max_linear")
        ]
        terms[0].init_buffers("cuda:0")
        st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
        var = VarValues({VarKey.ROBOT: st, VarKey.TIMING: timing} if term == "speed" else {VarKey.ROBOT: st})
        opt = FusedLBFGS(terms, LBFGSOptimizerConfig(fused=True, max_iter=1))
        opt.reset_fused(var)
        assert opt.fused
        assert opt._fused._window[2] > 1  # windows of frames, each with its halo
        assert opt._fused._width > 32  # (copies share a frame's slot)
        c, g, c0, g0 = wp.zeros(B), wp.zeros((B, st.tangent_dim)), wp.zeros(B), wp.zeros((B, st.tangent_dim))
        opt._fused.evaluate(var, c, g)
        terms[0].precompute(var, need_gradient=True)
        sparse_cost_and_gradient(terms[0], var, out_cost=c0, out_gradient=g0)
        assert c0.numpy().min() > 0.0
        np.testing.assert_allclose(c.numpy(), c0.numpy(), rtol=1e-5)
        np.testing.assert_allclose(g.numpy(), g0.numpy(), atol=1e-4 * np.abs(g0.numpy()).max())  # (sample ties)

    @requires_cuda
    def test_trajectory_most(self, monkeypatch: pytest.MonkeyPatch):
        # `per_block` rows keep a frame's first `most` kept items, in order, on copies or one; with no scan, every item
        robot, F, B = _robot("panda"), 4, 2
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (B, F, 1))
        for copies in (False, True):
            if not copies:
                monkeypatch.setattr(cuda_backend.CUDAFusedBackend, "team_policy", _one_copy)
            else:
                monkeypatch.undo()
            # items 1 and 2 kept (residuals 2 and 3), then item 1 alone, then every item (no scan)
            for most, every, cost in ((0, False, 0.5 * (4 + 9)), (1, False, 2.0), (0, True, 0.5 * (1 + 4 + 9))):
                var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))})
                opt = FusedGD([_FirstKept(F, most, every=every)], GDOptimizerConfig(fused=True, max_iter=1))
                opt.reset_fused(var)
                assert opt.fused
                assert (opt._fused._problem_threads > opt._fused._width) == copies
                c = wp.zeros(B)
                opt._fused.evaluate(var, c, None)
                np.testing.assert_allclose(c.numpy(), F * cost, rtol=1e-6)

    @requires_cuda
    def test_least_far_indices(self):
        # least_rows on copies: indices past float32's integers (2^24 + 1) picked exactly, each once
        robot = _robot("panda")
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (2, 1))
        var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))})
        opt = FusedGD([_LeastFar()], GDOptimizerConfig(fused=True, max_iter=1))
        opt.reset_fused(var)
        assert opt._fused._problem_threads > opt._fused._width  # (copies)
        c = wp.zeros(2)
        opt._fused.evaluate(var, c, None)
        np.testing.assert_allclose(c.numpy(), 0.5 * (1 + 4))

    @requires_cuda
    def test_trajectory_least_raises(self):
        # `per_block` rows pick no `least`: refused at build (`FusedLayout.item_rows`), not called without its j
        robot, F = _robot("panda"), 4
        q = np.tile(robot.spec.midrange_q.astype(np.float32), (2, F, 1))
        var = VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q, dtype=wp.float32))})
        opt = FusedGD([_FirstKept(F, 0, least=True)], GDOptimizerConfig(fused=True, max_iter=1))
        with pytest.raises(ValueError, match="`least` takes no `per_block`"):
            opt.reset_fused(var)

    @requires_cuda
    def test_trajectory_copies_per_frame(self):
        # a per-pose term on every frame (TrajectoryCost) beside copies: each frame its own problem (its shared memory)
        robot, F, B = _robot("h1"), 4, 2
        n, names, lim = robot.spec.num_actuated_joints, robot.spec.link_names, robot.spec.actuated_joint_limits
        q = (lim.mean(1) + 0.6 * np.random.default_rng(1).normal(size=(B, F, n))).astype(np.float32)
        links = [names.index(x) for x in ("left_ankle_link", "right_elbow_link")]
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, n)).reshape(B, F, -1, 7)[:, :, links, :3]
        box = np.eye(4, dtype=np.float32)[None]
        box[:, :3, 3] = (0.4, 0.0, 0.5)
        scene = WarpScene(1, "cuda:0").add("box", [[0.1, 0.3, 0.2]], poses=wp.array(box, dtype=wp.mat44))
        terms = [
            TrajectoryCost(SelfCollisionCost(robot, weight=5.0, margin=1.5), F),
            TrajectoryPositionCost(robot, links, T.astype(np.float32), weight=1.0),
            TrajectoryCollisionCost(robot, scene, F, weight=5.0, margin=0.05),  # (its spheres: copies)
        ]
        for t in terms:
            t.init_buffers("cuda:0")
        st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
        var = VarValues({VarKey.ROBOT: st})
        opt = FusedGD(terms, GDOptimizerConfig(fused=True, max_iter=1))
        opt.reset_fused(var)
        assert opt.fused
        assert wp.get_device().sm_count < 32 or opt._fused._problem_threads > opt._fused._width
        c, g, c0, g0 = wp.zeros(B), wp.zeros((B, st.tangent_dim)), wp.zeros(B), wp.zeros((B, st.tangent_dim))
        opt._fused.evaluate(var, c, g)
        for t in terms:
            t.precompute(var, need_gradient=True)
            sparse_cost_and_gradient(t, var, out_cost=c0, out_gradient=g0)
        np.testing.assert_allclose(c.numpy(), c0.numpy(), rtol=1e-5)
        np.testing.assert_allclose(g.numpy(), g0.numpy(), atol=1e-5 * np.abs(g0.numpy()).max())


class TestFusedFirstOrder:
    @requires_cuda
    @pytest.mark.parametrize(
        ("kind", "name", "kinds"),
        [  # (L-BFGS's kernels hold GD's and Adam's; its line-search batch outgrows SceneCollisionCost's buffers)
            ("gd", "h1", "frame rest scene"),
            ("adam", "panda", "pose limit rest"),
            ("lbfgs", "panda", "pose limit rest"),
            ("lbfgs", "panda", "pose limit selfcollision"),
            ("lbfgs", "h1", "pose limit smooth velocity"),
            ("lbfgs", "g1", "pose limit"),
        ],
    )
    def test_matches_unfused(self, kind: str, name: str, kinds: str):
        # GD / L-BFGS iterates to float32 (L-BFGS's largest passing step); a margin problem may drift, the batch not
        iters = 3 if kind == "lbfgs" else 20
        _base, s_base, c_base = _solve_first_order(kind, False, name, kinds, 37, iters)
        fu, s_fu, c_fu = _solve_first_order(kind, True, name, kinds, 37, iters)
        assert fu.fused
        np.testing.assert_allclose(c_fu.mean(), c_base.mean(), rtol=1e-2)
        assert np.mean(np.abs(c_fu - c_base) <= 1e-2 * c_base + 1e-6) >= 0.9
        assert np.mean(np.abs(s_fu.q.numpy() - s_base.q.numpy()).max(1) <= 2e-2) >= 0.9

    @requires_cuda
    @pytest.mark.parametrize("name", ["panda", "h1"])
    def test_approx_wolfe(self, name: str):
        # the largest trial passing Wolfe from the smallest's, else the smallest; the lowest-cost iterate: as L-BFGS
        robot, _, _, state = _problem(name, 37)
        goal = _problem(name, 37, seed=1)[3]()  # another configuration the smoothness pulls to, past some limits
        base, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER["wolfe"]
        runs = []
        for cls, ccls in ((base, base_cfg), (fu, fu_cfg)):
            st = state()
            terms = [SmoothnessCost(robot, prev_var=goal, weight=1.0), PositionLimit(robot, weight=50.0)]
            opt = cls(terms, ccls(fused=cls is fu, max_iter=8, early_stopping_interval=0, **fields))
            runs.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        (c_base, q_base), (c_fu, q_fu) = runs
        assert opt.fused
        np.testing.assert_allclose(c_fu, c_base, rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(q_fu, q_base, atol=1e-3)

    @requires_cuda
    @pytest.mark.parametrize("kind", ["adam", "lbfgs", "wolfe"])
    def test_step_api(self, kind: str):
        # reset + step (as PopulationSolver drives it) matches solve: Adam's moments and L-BFGS's history carry over
        _, _, fu, fu_cfg, fields = _FIRST_ORDER[kind]
        robot, links, targets, state = _problem("h1", 5)
        st = state()
        var = VarValues({VarKey.ROBOT: st})
        opt = fu(_terms(robot, links, targets, st, "pose limit"), fu_cfg(max_iter=6, **fields))
        opt.reset(var)
        for _ in range(6):
            opt.step(var)
        _, s_ref, c_ref = _solve_first_order(kind, True, "h1", "pose limit", 5, 6)
        np.testing.assert_allclose(opt.costs.numpy(), c_ref, rtol=1e-5)
        np.testing.assert_allclose(st.q.numpy(), s_ref.q.numpy(), atol=1e-5)

    @requires_cuda
    def test_active_dof_mask(self):
        # frozen tangent dims stay put, joints and the floating base alike (L-BFGS's kernels hold GD's)
        kind, mask = "lbfgs", np.ones(6 + 29, np.float32)
        mask[[0, 1, 5, 6 + 3, 6 + 15]] = 0.0
        mask_wp = wp.from_numpy(mask, dtype=wp.float32)
        _, s0, _ = _solve_first_order(kind, True, "g1", "pose limit", 8, 0)
        fu, s_fu, c_fu = _solve_first_order(kind, True, "g1", "pose limit", 8, 5, mask_wp)
        _, _, c_base = _solve_first_order(kind, False, "g1", "pose limit", 8, 5, mask_wp)
        assert fu.fused
        np.testing.assert_array_equal(s_fu.q.numpy()[:, [3, 15]], s0.q.numpy()[:, [3, 15]])
        np.testing.assert_array_equal(s_fu.T_world_base.numpy()[:, :2], s0.T_world_base.numpy()[:, :2])
        np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)

    @requires_cuda
    @pytest.mark.parametrize(("kind", "B", "F"), [("lbfgs", 1, 300), ("lbfgs", 24, 300), ("gd", 1, 200)])
    def test_past_a_block(self, kind: str, B: int, F: int):
        # trajectories of 300 and 200 frames past a block (2,400 and 1,600 threads): windows of whole frames, as unfused
        robot, names = _robot("ur5e"), _robot("ur5e").spec.link_names
        ee, lim = (
            [names.index("tool0")] + [names.index(n) for n in ("wrist_1_link", "forearm_link")] * (F == 200),
            robot.spec.actuated_joint_limits,
        )
        rng = np.random.default_rng(3)
        q = (lim.mean(1) + 0.3 * rng.normal(size=(B, F, len(lim)))).astype(np.float32)
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(B * F, -1))[:, ee, :3].reshape(B, F, len(ee), 3)
        base, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER[kind]
        out = []
        for cls, ccls in ((base, base_cfg), (fu, fu_cfg)):
            rest = ConfigurationCost(robot, rest_q=lim.mean(1)[None].astype(np.float32), weight=0.1)
            terms = [TrajectoryPositionCost(robot, ee, T.astype(np.float32), weight=5.0), TrajectoryCost(rest, F)]
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
            opt = cls(terms, ccls(fused=cls is fu, max_iter=10, early_stopping_interval=0, **fields))
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        assert opt.fused
        assert opt._fused._window[2] > 1
        assert opt._fused._problem_threads <= 1024
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-4)

    @requires_cuda
    def test_trajectory_base_smoothness(self):
        # a floating base's smoothness rows (order 1) fused under first-order solvers, as unfused (L-BFGS: GD's too)
        robot, F, B = _robot("h1"), 8, 2
        n, lim, rng = robot.spec.num_actuated_joints, robot.spec.actuated_joint_limits, np.random.default_rng(0)
        q = (lim.mean(1) + 0.3 * rng.normal(size=(B, F, n))).astype(np.float32)
        base = np.tile(np.array([0, 0, 0.8, 1, 0, 0, 0], np.float32), (B, F, 1))
        base[..., :3] += 0.05 * rng.normal(size=(B, F, 3)).astype(np.float32)
        links = [robot.spec.link_names.index(x) for x in ("left_ankle_link", "right_elbow_link")]
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, n), base.reshape(-1, 7)).reshape(B, F, -1, 7)
        base_cls, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER["lbfgs"]
        out = []
        for cls, ccls in ((base_cls, base_cfg), (fu, fu_cfg)):
            terms = [
                TrajectoryPositionCost(robot, links, T[:, :, links, :3].astype(np.float32), weight=3.0),
                TrajectorySmoothnessCost(robot, F, weight=0.5, base_weight=np.array([10.0] * 3 + [5.0] * 3)),
            ]
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32), T_world_base=wp.from_numpy(base, dtype=wp_vec7))
            opt = cls(terms, ccls(fused=cls is fu, max_iter=5, early_stopping_interval=0, **fields))
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.T_world_base.numpy()))
        assert opt.fused
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-3)

    @requires_cuda
    @pytest.mark.parametrize("kind", ["gd", "lm"])
    @pytest.mark.parametrize("joints", [4, 7])  # four lanes a frame (a base pose past them); eight (its rows' slots)
    def test_windows_base_smoothness(self, kind: str, joints: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        # a floating base's smoothness rows in windows with a halo: its frames' poses staged, its band rows, as unfused
        monkeypatch.setattr(FusedEvaluator, "_most_block", 256)
        if joints == 7:
            robot = _robot("panda")
        else:  # a chain of four revolute joints
            links = "".join(f'<link name="l{i}"/>' for i in range(5))
            chain = "".join(
                f'<joint name="j{i}" type="revolute"><parent link="l{i}"/><child link="l{i + 1}"/>'
                f'<origin xyz="0 0 0.2"/><axis xyz="{i % 2} {1 - i % 2} 0"/>'
                '<limit lower="-2" upper="2" effort="1" velocity="1"/></joint>'
                for i in range(4)
            )
            (tmp_path / "chain.urdf").write_text(f'<robot name="chain">{links}{chain}</robot>')
            robot = Robot.load(str(tmp_path / "chain.urdf"))
        F, B, n = 320 // joints, 2, robot.spec.num_actuated_joints
        lim, rng = robot.spec.actuated_joint_limits, np.random.default_rng(4)
        q = (lim.mean(1) + 0.3 * rng.normal(size=(B, F, n))).astype(np.float32)
        axis = 0.3 * rng.normal(size=(B, F, 3))  # rotated bases: every quaternion component counts
        angle = np.linalg.norm(axis, axis=-1, keepdims=True)
        xyz = np.array([0.0, 0.0, 0.8]) + 0.05 * rng.normal(size=(B, F, 3))
        base = np.concatenate([xyz, np.cos(angle / 2), np.sin(angle / 2) * axis / angle], -1).astype(np.float32)
        if kind == "lm":
            fields = {"lm_lambda": 1.0}  # (one step: as LM's, its rounding not magnified)
            base_cls, base_cfg, fu, fu_cfg = LMOptimizer, LMOptimizerConfig, FusedLM, LMOptimizerConfig
        else:
            base_cls, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER[kind]
        out = []
        for cls, ccls in ((base_cls, base_cfg), (fu, fu_cfg)):
            terms = [
                TrajectorySmoothnessCost(robot, F, weight=0.5, order=1, base_weight=np.array([10.0] * 3 + [5.0] * 3))
            ]
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32), T_world_base=wp.from_numpy(base, dtype=wp_vec7))
            opt = cls(terms, ccls(fused=cls is fu, max_iter=1, early_stopping_interval=0, **fields))
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy(), st.T_world_base.numpy()))
        assert opt.fused
        assert opt._fused._window[2] > 1  # windows, each with a halo
        assert opt._fused._window[1] >= 1
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4)
        for i in (1, 2):  # the joints' and the base's step
            step = out[0][i] - (q if i == 1 else base)
            np.testing.assert_allclose(out[1][i], out[0][i], atol=3e-5 * np.abs(step).max())

    @requires_cuda
    @pytest.mark.parametrize("kind", ["lbfgs", "lm"])  # (L-BFGS's kernels hold GD's)
    def test_windows(self, kind: str, monkeypatch: pytest.MonkeyPatch):
        # 60 frames on 256-thread blocks: windows of whole frames, each its halo of the terms' reach, as unfused

        monkeypatch.setattr(FusedEvaluator, "_most_block", 256)
        robot, F, B = _robot("ur5e"), 60, 2
        ee, lim = [robot.spec.link_names.index("tool0")], robot.spec.actuated_joint_limits
        rng = np.random.default_rng(11)
        q = (lim.mean(1) + 0.3 * rng.normal(size=(B, F, len(lim)))).astype(np.float32)
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(B * F, -1))[:, ee, :3].reshape(B, F, 1, 3)
        if kind == "lm":
            base, base_cfg, fu, fu_cfg, fields = LMOptimizer, LMOptimizerConfig, FusedLM, LMOptimizerConfig, {}
        else:
            base, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER[kind]
        out = []
        for cls, ccls in ((base, base_cfg), (fu, fu_cfg)):
            terms = [
                TrajectoryPositionCost(robot, ee, T.astype(np.float32), weight=5.0),
                TrajectorySmoothnessCost(robot, F, weight=1.0, order=2),
                TrajectoryLimitCost(robot, F, 1, -0.2, 0.2, weight=2.0, dt=0.5),
            ]
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
            opt = cls(terms, ccls(fused=cls is fu, max_iter=5, early_stopping_interval=0, **fields))
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        assert opt.fused
        assert opt._fused._window[2] > 1
        assert opt._fused._window[1] == 4
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-3)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-3)

    @requires_cuda
    def test_windows_past_memory(self):
        # a one-block trajectory past a block's shared memory: windows of whole frames, its launches, as unfused
        kind, robot, F, B = "lbfgs", _robot("ur5e"), 32, 2
        lim = robot.spec.actuated_joint_limits
        q = (lim.mean(1) + 0.3 * np.random.default_rng(5).normal(size=(B, F, len(lim)))).astype(np.float32)
        base, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER[kind]
        out = []
        for cls, ccls in ((base, base_cfg), (fu, fu_cfg)):
            terms = [_FarSmoothness(robot, F, weight=1.0, order=2), TrajectoryLimitCost(robot, F, 1, -0.2, 0.2, dt=0.5)]
            st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
            opt = cls(terms, ccls(fused=cls is fu, max_iter=5, early_stopping_interval=0, **fields))
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        assert opt.fused
        assert opt._fused._window[2] > 1
        assert opt._step_launches
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-4)

    @requires_cuda
    @pytest.mark.parametrize("fused", [False, True])
    def test_fixed_base_smoothness_raises(self, fused: bool):
        # base rows on a fixed-base robot: fused refuses them as unfused does (no base pose to write into)
        base, base_cfg, fu, fu_cfg, fields = _FIRST_ORDER["wolfe"]  # (its gradient alone: no unfused pattern built)
        robot, F = _robot("panda"), 4
        q = np.tile(robot.spec.midrange_q, (2, F, 1)).astype(np.float32)
        st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
        terms = [TrajectorySmoothnessCost(robot, F, weight=1.0, base_weight=1.0)]
        cls, ccls = (fu, fu_cfg) if fused else (base, base_cfg)
        opt = cls(terms, ccls(fused=fused, max_iter=1, early_stopping_interval=0, **fields))
        with pytest.raises(ValueError, match="floating-base"):
            opt.solve(VarValues({VarKey.ROBOT: st}))

    @requires_cuda
    def test_capped_after_uncapped(self):
        # an uncapped solve, then a capped one alike: the capped trials' kernel its own, each step within the cap
        _, _, fu, fu_cfg, fields = _FIRST_ORDER["lbfgs"]
        robot, links, targets, state = _problem("panda", 5)
        for cap in (0.0, 0.01):
            st = state()
            st.max_joint_step = cap
            q0 = st.q.numpy()
            opt = fu(_terms(robot, links, targets, st, "pose"), fu_cfg(max_iter=3, early_stopping_interval=0, **fields))
            opt.solve(VarValues({VarKey.ROBOT: st}))
            assert opt.fused
        assert np.abs(st.q.numpy() - q0).max() <= 3 * 0.01 + 1e-5

    @requires_cuda
    def test_larger_cap_reused(self):
        # a capped solve, then a larger cap on the same optimizer: its last step (the other iterate's) as a new one's
        _, _, fu, fu_cfg, _ = _FIRST_ORDER["lbfgs"]
        robot, links, targets, state = _problem("panda", 5)
        out = []
        for caps in ((0.01, 0.05), (0.05,)):
            opt = fu(_terms(robot, links, targets, state(), "pose"), fu_cfg(max_iter=2, early_stopping_interval=0))
            for cap in caps:
                st = state()
                st.max_joint_step = cap
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
            assert opt.fused
            assert opt._iterates is not None  # (two steps: the last into the other iterate)
            out.append((costs.numpy(), st.q.numpy()))
        np.testing.assert_allclose(out[0][1], out[1][1], atol=1e-6)
        np.testing.assert_allclose(out[0][0], out[1][0], rtol=1e-5)

    @requires_cuda
    def test_dt_batch(self):
        # a time step every two plans: fused costs as unfused; three plans raise as unfused, built or reused
        robot, F = _robot("panda"), 8
        rng = np.random.default_rng(0)
        q = (robot.spec.midrange_q + np.cumsum(rng.normal(0, 0.1, (4, F, 7)), axis=1)).astype(np.float32)
        term = TrajectoryLimitCost(robot, F, 1, -0.2, 0.2, weight=2.0, dt=wp.array([0.5, 0.25], dtype=wp.float32))

        def var(B: int) -> VarValues:
            return VarValues({VarKey.ROBOT: robot.state(q=wp.from_numpy(q[:B], dtype=wp.float32))})

        opt, v = FusedLBFGS([term], LBFGSOptimizerConfig(fused=True, max_iter=1)), var(4)
        opt.reset_fused(v)
        assert opt.fused
        c, g, c0, g0 = wp.zeros(4), wp.zeros((4, 7 * F)), wp.zeros(4), wp.zeros((4, 7 * F))
        opt._fused.evaluate(v, c, g)
        term.precompute(v, need_gradient=True)
        sparse_cost_and_gradient(term, v, out_cost=c0, out_gradient=g0)
        assert c0.numpy().min() > 0.0
        np.testing.assert_allclose(c.numpy(), c0.numpy(), rtol=1e-5)
        for solver in (opt, FusedLBFGS([term], LBFGSOptimizerConfig(fused=True)), LBFGSOptimizer([term])):
            with pytest.raises(ValueError, match="multiple of the dt batch"):
                solver.solve(var(3))

    @requires_cuda
    def test_new_dt(self):
        # a limit term's new time step (another array) reaches its fused args, as unfused
        robot, F, B = _robot("panda"), 8, 2
        rng = np.random.default_rng(0)
        q = (robot.spec.midrange_q + np.cumsum(rng.normal(0, 0.1, (B, F, 7)), axis=1)).astype(np.float32)
        term = TrajectoryLimitCost(robot, F, 1, -0.2, 0.2, weight=2.0, dt=0.5)
        st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
        var = VarValues({VarKey.ROBOT: st})
        opt = FusedLBFGS([term], LBFGSOptimizerConfig(fused=True, max_iter=1))
        for dt in (0.5, 0.25):
            term.set_dt(dt)
            opt.reset_fused(var)
            assert opt.fused
            c, g, c0, g0 = wp.zeros(B), wp.zeros((B, st.tangent_dim)), wp.zeros(B), wp.zeros((B, st.tangent_dim))
            opt._fused.evaluate(var, c, g)
            term.precompute(var, need_gradient=True)
            sparse_cost_and_gradient(term, var, out_cost=c0, out_gradient=g0)
            assert c0.numpy().min() > 0.0
            np.testing.assert_allclose(c.numpy(), c0.numpy(), rtol=1e-5)

    @requires_cuda
    @pytest.mark.parametrize("change", ["valid", "history", "contacts"])
    def test_new_rows(self, change: str):
        # valid lengths (its mask turned on), a history or contacts of another batch, set after its args were packed
        robot, F, B = _robot("panda"), 8, 2
        ee, rng = [robot.spec.link_names.index("panda_link8")], np.random.default_rng(0)
        q = (robot.spec.midrange_q + np.cumsum(rng.normal(0, 0.1, (B, F, 7)), axis=1)).astype(np.float32)
        T = robot.forward_kinematics_numpy((q + 0.2).reshape(-1, 7))[:, ee, :3].reshape(B, F, 1, 3).astype(np.float32)
        if change == "valid":
            term = TrajectoryPositionCost(robot, ee, T, weight=5.0)
        elif change == "history":
            term = TrajectorySmoothnessCost(robot, F, weight=1.0, order=2)
        else:
            term = TrajectoryContactCost(robot, T[0], np.tile(ee, (F, 1)), np.ones((F, 1), bool), 0.01, 3.0)
        st = robot.state(q=wp.from_numpy(q, dtype=wp.float32))
        var = VarValues({VarKey.ROBOT: st})
        opt = FusedLBFGS([term], LBFGSOptimizerConfig(fused=True, max_iter=1))
        opt.reset_fused(var)
        opt._fused.evaluate(var, wp.zeros(B), wp.zeros((B, st.tangent_dim)))  # (its args packed)
        if change == "valid":
            term.set_valid_lengths(np.array([F, 3], np.int32))
        elif change == "history":
            term.set_history(wp.array(q[:, :3] - 0.3), 1, True)
        else:
            term.set_contacts(wp.array(T + 0.1), wp.array(np.ones((B, F, 1), bool), dtype=wp.bool))
        opt.reset_fused(var)
        assert opt.fused
        c, g, c0, g0 = wp.zeros(B), wp.zeros((B, st.tangent_dim)), wp.zeros(B), wp.zeros((B, st.tangent_dim))
        opt._fused.evaluate(var, c, g)
        term.precompute(var, need_gradient=True)
        sparse_cost_and_gradient(term, var, out_cost=c0, out_gradient=g0)
        np.testing.assert_allclose(c.numpy(), c0.numpy(), rtol=1e-5)
        np.testing.assert_allclose(g.numpy(), g0.numpy(), rtol=1e-4, atol=1e-4)

    @requires_cuda
    def test_weight_decay(self):
        # weight decay (GD): GDOptimizer's launches decay the step, the fused kernel its terms' cost and gradient
        robot, links, targets, state = _problem("panda", 4)
        out = []
        for cls in (GDOptimizer, FusedGD):
            st = state()
            opt = cls(
                _terms(robot, links, targets, st, "pose"), GDOptimizerConfig(fused=False, max_iter=4, weight_decay=0.1)
            )
            out.append((opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        assert opt.fused
        assert opt._step_launches
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4)
        np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-5)


def _hand_problem(B: int, mode: str, seed: int = 0) -> Tuple[List[Cost], RobotState]:
    """Floating Allegro: wrist/tip "vectors" (soft-gated), world tip "positions" (Huber rows) or chain "directions"."""
    from robokit.assets.robots.end_effectors import allegro_hand
    from robokit.costs.dense.frame_vector_cost import FrameVectorCost

    robot = Robot.load(str(allegro_hand.URDF_PATH_RIGHT))
    names = robot.spec.link_names
    tips = [names.index(n) for n in ("link_15.0_tip", "link_3.0_tip", "link_7.0_tip", "link_11.0_tip")]
    mids = [names.index(n) for n in ("link_14.0", "link_2.0", "link_6.0", "link_10.0")]
    wrist = names.index("wrist")
    if mode == "vectors":
        origins, tasks = [wrist] * 4 + [tips[0]] * 3, tips + tips[1:]
    elif mode == "positions":
        origins, tasks = [-1] * 5, [wrist, *tips]
    else:
        origins, tasks = mids, tips
    rng = np.random.default_rng(seed)
    nq = robot.spec.num_actuated_joints
    lim = robot.spec.actuated_joint_limits
    q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.random((B, nq))).astype(np.float32)
    q0 = np.clip(q_true + 0.2 * rng.normal(size=(B, nq)), lim[:, 0], lim[:, 1]).astype(np.float32)
    base = np.tile(np.array([0.1, 0, 0.3, 1, 0, 0, 0], np.float32), (B, 1))
    base0 = base + np.array([0.02, -0.01, 0.03, 0, 0, 0, 0], np.float32)
    T = robot.forward_kinematics_numpy(q_true, base)[..., :3]
    targets = np.stack([T[:, t] - (T[:, o] if o >= 0 else 0.0) for o, t in zip(origins, tasks)], 1) * 1.1

    def terms(prev: RobotState) -> list:
        kw = {
            "vectors": {"soft_gate_start_distance": 0.05, "soft_gate_full_distance": 0.01, "weight": 2.0},
            "positions": {"huber_delta": 0.02, "weight": [0.5, 4.0, 4.0, 4.0, 4.0], "weight_mode": "normalized"},
            "directions": {"direction_only": True, "weight": 1.0},
        }[mode]
        fv = FrameVectorCost(robot, origins, tasks, wp.from_numpy(targets.astype(np.float32), dtype=wp.float32), **kw)
        smooth = SmoothnessCost(robot, prev_var=prev, weight=0.03, base_weight=0.1)
        return [fv, smooth, ConfigurationCost(robot, rest_q="midrange", weight=0.001), PositionLimit(robot, weight=1.0)]

    def state() -> RobotState:
        return robot.state(q=wp.from_numpy(q0, dtype=wp.float32), T_world_base=wp.from_numpy(base0, dtype=wp_vec7))

    return terms, state


class TestFusedFrameVector:
    @requires_cuda
    @pytest.mark.parametrize("mode", ["vectors", "positions", "directions"])
    def test_matches_lm(self, mode: str):
        # point-pair rows fused: one step agrees with LMOptimizer to float32 rounding, ten to the same costs
        for iters, atol in ((1, 1e-3), (10, 5e-2)):
            out = []
            for cls, ccls in ((LMOptimizer, LMOptimizerConfig), (FusedLM, LMOptimizerConfig)):
                terms, state = _hand_problem(29, mode)
                st, prev = state(), state()
                cfg = ccls(fused=cls is FusedLM, max_iter=iters, lm_lambda=1e-2, early_stopping_interval=0)
                opt = cls(terms(prev), cfg)
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, st, costs.numpy()))
            (_lm, s_lm, c_lm), (fu, s_fu, c_fu) = out
            assert fu.fused
            np.testing.assert_allclose(c_fu, c_lm, rtol=1e-2, atol=1e-6)
            np.testing.assert_allclose(s_fu.q.numpy(), s_lm.q.numpy(), atol=atol)
            np.testing.assert_allclose(s_fu.T_world_base.numpy(), s_lm.T_world_base.numpy(), atol=atol)

    def test_cpu_matches_lm(self):
        with wp.ScopedDevice("cpu"):
            self.test_matches_lm("vectors")


@wp.struct
class _RestArgs:
    rest: wp.array2d(dtype=wp.float32)
    weight: wp.array1d(dtype=wp.float32)


class _RestCost(ConfigurationCost):
    """A rest-pose term whose device functions are written here, outside robokit: no optimizer change needed."""

    def compute_weighted_residual_and_jacobian_func(self, state: RobotState, layout: FusedLayout) -> Tuple[Any, Any]:
        add, own = layout.add(), layout.own()

        @fused_func(layout, "rest")
        def func(p: _RestArgs, k: RobotState.Fused, s: layout.Sums) -> layout.Sums:
            en, q = own(k, 0)  # (not `e`: Warp hashes `e.index` as `wp.e`)
            w = p.weight[en.index]
            return add(
                s, k, w * (q - p.rest[k.problem // wp.max(1, k.num_problems // p.rest.shape[0]), en.index]), w, en
            )

        args = _RestArgs()
        args.rest, args.weight = self.rest_q, self.residual_weight
        return func, args


class TestLaneCosts:
    @requires_cuda
    @pytest.mark.parametrize(("cls", "ccls"), [(FusedLM, LMOptimizerConfig), (FusedLBFGS, LBFGSOptimizerConfig)])
    def test_new_term_fuses(self, cls: type, ccls: type):
        # a term robokit's optimizers never saw fuses through its `compute_weighted_residual_and_jacobian_func` alone
        robot, links, targets, state = _problem("panda", 16)
        out = []
        for c, cc in (
            (
                LMOptimizer if cls is FusedLM else LBFGSOptimizer,
                LMOptimizerConfig if cls is FusedLM else LBFGSOptimizerConfig,
            ),
            (cls, ccls),
        ):
            terms: list = [PositionCost(robot, links, wp.clone(targets), weight=10.0)]
            terms.append(_RestCost(robot, rest_q="midrange", weight=0.3))
            st = state()
            opt = c(terms, cc(max_iter=8, early_stopping_interval=0))
            _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
            out.append((opt, costs.numpy()))
        (_, c_base), (fu, c_fu) = out
        assert fu.fused
        np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)


class TestFusedMimic:
    @requires_cuda
    @pytest.mark.parametrize(
        ("name", "names"),
        [("panda", ("panda_hand", "panda_rightfinger")), ("ability_hand", ("thumb_anchor", "index_anchor"))],
    )
    def test_matches_unfused(self, name: str, names: Tuple[str, ...]):
        # mimic joints on threads of their own, their Jacobian columns on their actuated joints': as unfused LM
        robot = Robot.load(load_robot_description(f"{name}_description"))
        links = [robot.spec.link_names.index(n) for n in names]
        rng, lim = np.random.default_rng(0), robot.spec.actuated_joint_limits
        q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.uniform(0.2, 0.8, (37, len(lim)))).astype(np.float32)
        q0 = np.clip(q_true + 0.1 * rng.normal(size=q_true.shape), lim[:, 0], lim[:, 1]).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_true)[:, links], dtype=wp_vec7)
        for iters, atol in ((1, 1e-3), (10, 5e-2)):
            out = []
            for cls in (LMOptimizer, FusedLM):
                st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32))
                terms = [PositionCost(robot, links, wp.clone(targets), weight=10.0)]
                terms += [RotationCost(robot, links, wp.clone(targets), weight=1.0)]
                cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=iters, early_stopping_interval=0, lm_lambda=1e-2)
                opt = cls(terms, cfg)
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, costs.numpy(), st.q.numpy()))
            (_, c_base, q_base), (fused, c_fu, q_fu) = out
            assert fused.fused
            np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
            np.testing.assert_allclose(q_fu, q_base, atol=atol)

    @requires_cuda
    @pytest.mark.parametrize("kind", ["lm", "gd"])
    def test_past_a_warp(self, kind: str):
        # G1 with Inspire hands (41 joints, 12 mimic): 64 threads a block via shared memory, as unfused; clamped LM too
        robot = Robot.load(str(g1_inspire.URDF_PATH))
        names = ("hand_base_link", "thumb_proximal_base", "index_proximal")
        links = [robot.spec.link_names.index(s + n) for s in ("L_", "R_") for n in names]
        rng, lim = np.random.default_rng(0), robot.spec.actuated_joint_limits
        q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.uniform(0.2, 0.8, (37, len(lim)))).astype(np.float32)
        q0 = (q_true + 0.1 * rng.normal(size=q_true.shape)).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_true)[:, links], dtype=wp_vec7)
        lm: Tuple[Any, ...] = (LMOptimizer, LMOptimizerConfig, FusedLM, LMOptimizerConfig, {"lm_lambda": 1e-2})
        base, ccls, fu, _, fields = lm if kind == "lm" else _FIRST_ORDER["gd"]

        def terms() -> List[Any]:
            return [PositionCost(robot, links, wp.clone(targets), weight=10.0), PositionLimit(robot, weight=10.0)]

        for iters, atol in ((1, 1e-3), (10, 5e-2)) if kind == "lm" else ((20, 1e-3),):
            out = []
            for cls in (base, fu):
                st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32))
                opt = cls(terms(), ccls(fused=cls is fu, max_iter=iters, early_stopping_interval=0, **fields))
                _, costs = opt.solve(VarValues({VarKey.ROBOT: st}))
                out.append((opt, costs.numpy(), st.q.numpy()))
            (_, c_base, q_base), (fused, c_fu, q_fu) = out
            assert fused.fused
            assert fused._fused._width == 64
            np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
            np.testing.assert_allclose(q_fu, q_base, atol=atol)
        if kind == "lm":
            st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32))
            st.clamp_q_on_integrate = True
            opt = FusedLM(terms(), LMOptimizerConfig(fused=True, max_iter=1))
            opt.solve(VarValues({VarKey.ROBOT: st}))
            assert opt.fused
            assert opt._step_launches


def _example(name: str) -> Any:
    """One of `robokit/examples/optimization/basic` as a module: its terms."""
    spec = importlib.util.spec_from_file_location(
        name, Path(robokit.__file__).parent / "examples" / "optimization" / "basic" / f"{name}.py"
    )
    module = sys.modules[name] = importlib.util.module_from_spec(spec)  # (Warp 1.10's set_module_options looks it up)
    spec.loader.exec_module(module)
    return module


def _vector_problem(name: str, B: int) -> Tuple[Any, Any, Callable[[], VarValues]]:
    """An example (module), its term and fresh `VarValues` of `B` starts near its own, on CUDA."""
    module, rng = _example(name), np.random.default_rng(0)
    if name == "04_curve_fit":
        t = np.linspace(0.0, 2.0, 80, dtype=np.float32)
        task, start = module.CurveFitCost(t, 2.5 * np.exp(-1.3 * t) + 0.4, "cuda:0"), [1.0, -0.2, 0.0]
    else:
        task = module.RastriginCost() if name == "03_multi_candidate" else module.RosenbrockCost()
        start = [0.3, 0.2] if name == "03_multi_candidate" else [-1.2, 1.0]
    x = (np.asarray(start) + 0.2 * rng.standard_normal((B, len(start)))).astype(np.float32)
    var = lambda: VarValues.from_var(VectorVar(wp.array(x, dtype=wp.float32, device="cuda:0")), module.Key(0))
    return module, task, var


class TestFusedVector:
    """The examples' own terms on a `VectorVar` (an entry a thread): fused as unfused, masked, scoring a population."""

    @requires_cuda
    @pytest.mark.parametrize(  # (02's RosenbrockCost is 01's; L-BFGS's kernels hold GD's; Rastrigin has no Jacobian)
        ("kind", "name"),
        [("lm", "01_rosenbrock"), ("lm", "04_curve_fit")]
        + [("lbfgs", n) for n in ("01_rosenbrock", "03_multi_candidate", "04_curve_fit")],
    )
    def test_matches_unfused(self, name: str, kind: str):
        _, task, values = _vector_problem(name, 37)
        gradient = {"gradient_mode": "analytic_gradient"} if name == "03_multi_candidate" else {}
        base, base_cfg, fu, fu_cfg, fields = {
            "lm": (LMOptimizer, LMOptimizerConfig, FusedLM, LMOptimizerConfig, {}),
            "gd": (*_FIRST_ORDER["gd"][:-1], {"learning_rate": 1e-3, **gradient}),
            "lbfgs": (*_FIRST_ORDER["lbfgs"][:-1], gradient),
        }[kind]
        # to float32 rounding, but for the odd ill-conditioned problem (the curve fit's, cond(JᵀJ) ~ 1e10 near rate 0)
        for iters in (1, 3):
            out = []
            for cls, ccls in ((base, base_cfg), (fu, fu_cfg)):
                var = values()
                opt = cls([task], ccls(fused=cls is fu, max_iter=iters, early_stopping_interval=0, **fields), "cuda:0")
                _, costs = opt.solve(var)
                out.append((opt, costs.numpy(), next(iter(var.values())).x.numpy()))
            (_, c_base, x_base), (opt, c_fu, x_fu) = out
            assert opt.fused
            np.testing.assert_allclose(c_fu.mean(), c_base.mean(), rtol=1e-2)
            assert np.mean(np.abs(c_fu - c_base) <= 1e-3 * c_base + 1e-5) >= 0.9
            assert np.mean(np.abs(x_fu - x_base).max(1) <= 1e-3) >= 0.9

    @requires_cuda
    def test_score_total_each_variable(self):
        # a score's total built for a six-joint robot's lanes, then for a six-entry vector's: each its own lane type
        robot, q, out = _robot("ur5e"), np.full((2, 6), 0.5, np.float32), []
        for vector in (False, True):
            if vector:
                values = VarValues.from_var(VectorVar(wp.array(q, device="cuda:0")), VarKey.QPOS_OFFSET)
                prior = ConfigurationCost(rest_q=np.zeros(6, np.float32), var_key=VarKey.QPOS_OFFSET)
            else:
                values = VarValues({VarKey.ROBOT: robot.state(wp.array(q, device="cuda:0"))})
                prior = ConfigurationCost(robot, rest_q=np.zeros(6, np.float32))
            score = CompositeCost([prior], thresholds=[None])
            score.var_key = prior.var_key
            opt = FusedLM([score], LMOptimizerConfig(fused=True))
            opt.reset_fused(values)
            assert opt.fused
            scores = wp.zeros(2, device="cuda:0")
            opt._fused.evaluate(values, scores, None)
            out.append(scores.numpy())
        np.testing.assert_allclose(out, 0.75, rtol=1e-6)  # (½ score²: six rows of 0.5)

    @requires_cuda
    def test_score_bounds_need_logical_rows(self):
        # nonzero bounds on rows without their logical rows (one row index; a raw square) run unfused; zero ones fuse
        module = _example("01_rosenbrock")
        x = np.array([[1.0, 1.5], [1.0, 1.0]], np.float32)  # Rosenbrock's residuals (0, 5), then (0, 0)
        values = lambda: VarValues.from_var(VectorVar(wp.array(x, device="cuda:0")), module.Key.X)
        cases = [(module.RosenbrockCost, [10.0, 1.0], [False, True]), (module.RosenbrockCost, 0.0, [False, True])]
        cases.append((lambda: _UnitRows(module.Key.X, "square"), 2.0, [True, True]))
        for task, bound, valid in cases:

            def score() -> CompositeCost:
                term = CompositeCost([task()], thresholds=[bound])
                term.var_key = module.Key.X
                return term

            expected = score().compute_weighted_residual(values()).numpy()[:, 0]
            np.testing.assert_array_equal(np.isfinite(expected), valid)
            if bound != 0.0:  # (base's rule: a nonzero bound only on rows that give their logical rows)
                with pytest.raises(FusionError):
                    FusedLM([score()], LMOptimizerConfig(fused=True)).reset_fused(values())
                opt = LMOptimizer([score()], LMOptimizerConfig(fused="auto"), "cuda:0")
                opt.reset_fused(values())
                assert not opt.fused
                continue
            fused, var = score(), values()
            opt = FusedLM([fused], LMOptimizerConfig(fused=True))
            opt.reset_fused(var)
            assert opt.fused
            scores = wp.zeros(len(x), device="cuda:0")
            fused.precompute(var)
            opt._fused.evaluate(var, scores, None)
            np.testing.assert_array_equal(np.isfinite(scores.numpy()), valid)

    @requires_cuda
    def test_active_dof_mask(self):
        # a frozen entry stays put; the other moves as the unfused LM moves it
        _, task, values = _vector_problem("01_rosenbrock", 8)
        mask = wp.array([1.0, 0.0], dtype=wp.float32, device="cuda:0")
        out = []
        for cls in (LMOptimizer, FusedLM):
            var = values()
            cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=4, early_stopping_interval=0)
            cls([task], cfg, "cuda:0", mask).solve(var)
            out.append(next(iter(var.values())).x.numpy())
        np.testing.assert_array_equal(out[1][:, 1], next(iter(values().values())).x.numpy()[:, 1])
        np.testing.assert_allclose(out[1], out[0], atol=1e-5)

    @requires_cuda
    def test_sampling_scores(self):
        # sampling alone (ES): a fused LM, never stepped, scores each draw in one kernel, as the terms' kernels do
        module, task, values = _vector_problem("02_solvers", 4)

        class Unfused(module.RosenbrockCost):
            def fused_args(self, state: VectorVar, layout: FusedLayout) -> None:
                return None

        best = []
        for t in (Unfused(), task):
            sampler = GaussianSamplerConfig(var_key=module.Key.X, num_draws=64, weighting="fitness_shaping", seed=0)
            config = PopulationSolverConfig([Stage(8)], [sampler], cuda_graph_mode="none", fused=t is task)
            solver = PopulationSolver([[t]], config, "cuda:0")
            solver.solve(values())
            best.append(solver.best_costs.numpy())
        assert solver._optimizers == [None]
        assert solver._scorers[0].fused
        np.testing.assert_allclose(best[1], best[0], rtol=1e-5, atol=1e-7)

    @requires_cuda
    @pytest.mark.parametrize("name", ["05_mpc_pendulum", "06_mpc_navigation"])
    def test_rollouts(self, name: str):
        # the MPC examples' rollouts, a draw's actions an entry a thread: scored as unfused
        module, (n, dtype) = _example(name), (64, wp.vec2) if name == "05_mpc_pendulum" else (128, wp.vec4)

        class Unfused(module.RolloutCost):
            def fused_args(self, state: VectorVar, layout: FusedLayout) -> None:
                return None

        best = []
        for cls in (Unfused, module.RolloutCost):
            task = cls(wp.array(module.INITIAL[None], dtype=dtype, device="cuda:0"))
            var = VarValues({VarKey.ACTION: VectorVar(wp.zeros((1, n), device="cuda:0"))})
            sampler = GaussianSamplerConfig(var_key=VarKey.ACTION, num_draws=512, init_std=module.STD, seed=0)
            config = PopulationSolverConfig([Stage(4)], [sampler], cuda_graph_mode="none", fused=cls is not Unfused)
            solver = PopulationSolver([[task]], config, "cuda:0")
            solver.solve(var)
            best.append(solver.best_costs.numpy())
        assert solver._scorers[0].fused
        assert solver._scorers[0]._fused._width == n
        np.testing.assert_allclose(best[1], best[0], rtol=1e-5)

    @requires_cuda
    @pytest.mark.parametrize("n", [64, 128])  # past a warp: a problem a block of 64 (128) threads; (the unfused
    # optimizers' dense Jᵀr tile takes up to ~150 entries)
    def test_wide(self, n: int):
        # first-order steps, LM's (past a warp: LMOptimizer's launches, terms fused), a population's scores as unfused
        rng = np.random.default_rng(0)
        x0, rest, w = rng.normal(size=(8, n)), rng.normal(size=(1, n)), rng.uniform(0.5, 2.0, n)

        def var() -> VarValues:
            return VarValues({VarKey.ACTION: VectorVar(wp.array(x0.astype(np.float32), device="cuda:0"))})

        def term(cls: type = ConfigurationCost) -> ConfigurationCost:
            return cls(rest_q=rest.astype(np.float32), weight=w.astype(np.float32), var_key=VarKey.ACTION)

        for kind in ("gd", "lbfgs"):
            base, base_cfg, fu, fu_cfg = _FIRST_ORDER[kind][:-1]
            out = []
            for cls, ccls in ((base, base_cfg), (fu, fu_cfg)):
                v = var()
                opt = cls([term()], ccls(fused=cls is fu, max_iter=5, early_stopping_interval=0), "cuda:0")
                out.append((opt.solve(v)[1].numpy(), v.get(VarKey.ACTION).x.numpy()))
            assert opt.fused
            np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-5)
            np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-5)
        costs = [
            cls([term()], LMOptimizerConfig(fused=cls is FusedLM, max_iter=3)).solve(var())[1].numpy()
            for cls in (LMOptimizer, FusedLM)
        ]
        lm = FusedLM([term()], LMOptimizerConfig(fused=True, max_iter=1))
        lm.solve(var())
        assert lm.fused
        assert lm._step_launches == (n > 64)
        np.testing.assert_allclose(costs[1], costs[0], rtol=1e-5, atol=1e-9)
        best = []
        for fused in (False, True):
            t = term() if fused else term(_UnfusedConfiguration)
            sampler = GaussianSamplerConfig(var_key=VarKey.ACTION, num_draws=32, seed=0)
            config = PopulationSolverConfig([Stage(4)], [sampler], cuda_graph_mode="none", fused=fused)
            solver = PopulationSolver([[t]], config, "cuda:0")
            solver.solve(var())
            best.append(solver.best_costs.numpy())
        assert solver._scorers[0].fused
        np.testing.assert_allclose(best[1], best[0], rtol=1e-5)

    @requires_cuda
    @pytest.mark.parametrize(("n", "items"), [(32, 1), (64, 1), (16, 2)])
    def test_item_lanes(self, n: int, items: int):
        # items ±x[-1], the positive kept, as unfused (32: shuffled; 64: staged; 16: two teams a warp, log 0 on each)
        x0 = np.random.default_rng(0).uniform(0.5, 2.0, (8, n)).astype(np.float32)
        x0[::2, -1] *= -1.0
        out = []
        for cls in (GDOptimizer, FusedGD):
            var = VarValues({VarKey.ACTION: VectorVar(wp.array(x0, device="cuda:0"))})
            cfg = GDOptimizerConfig(fused=cls is FusedGD, max_iter=3, early_stopping_interval=0, learning_rate=0.1)
            opt = cls([_LogEntry(n - 1, items)], cfg, "cuda:0")
            out.append((opt.solve(var)[1].numpy(), var.get(VarKey.ACTION).x.numpy()))
        assert opt.fused
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(out[1][1], out[0][1], rtol=1e-5)

    @requires_cuda
    def test_elements_past_a_warp(self):
        # element rows on 64 entries (entry 32's from elements 29-31, a warp below): one masked LM step as unfused
        rng = np.random.default_rng(0)
        x0 = rng.normal(size=(4, 64)).astype(np.float32)
        mask = wp.array(rng.integers(0, 2, 64).astype(np.float32), device="cuda:0")
        out = []
        for fused in (False, True):
            var = VarValues({VarKey.ACTION: VectorVar(wp.array(x0, device="cuda:0"))})
            cfg = LMOptimizerConfig(fused=fused, max_iter=1, lm_lambda=1.0)
            opt = (FusedLM if fused else LMOptimizer)([_Elements()], cfg, "cuda:0", mask)
            out.append((opt.solve(var)[1].numpy(), var.get(VarKey.ACTION).x.numpy()))
        assert opt.fused
        frozen = mask.numpy() == 0
        np.testing.assert_array_equal(out[1][1][:, frozen], x0[:, frozen])
        assert np.abs(out[1][1] - x0).max() > 0.1
        np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(out[1][1], out[0][1], rtol=1e-4, atol=1e-5)

    @pytest.mark.parametrize("device", ["cuda:0", "cpu"])
    def test_pairs_masked(self, device: str):
        # pairs' JᵀJ by both entries' masks: Σ x - 1 from zero, x0 alone free, steps 1 / (1 + λ) (not ~500), CUDA, CPU
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("FusedLM fuses on CUDA")
        key, n, out = (VarKey.ACTION, 2, []) if device != "cpu" else (VarKey.ROBOT, 7, [])
        with wp.ScopedDevice(device):
            mask = wp.array(np.eye(n, dtype=np.float32)[0])
            for fused in (False, True):
                x = wp.zeros((2, n), dtype=wp.float32)
                var = VarValues({key: VectorVar(x) if key == VarKey.ACTION else _robot("panda").state(x)})
                cfg = LMOptimizerConfig(fused=fused, max_iter=1, lm_lambda=1e-3)
                term = _Sum(key)
                opt = (FusedLM if fused else LMOptimizer)([term], cfg, device, mask)
                opt.solve(var)
                out.append(term._x(var).numpy())
            assert opt.fused
        np.testing.assert_allclose(out[0], np.tile(np.eye(n)[0] / 1.001, (2, 1)), rtol=1e-5)
        np.testing.assert_allclose(out[1], out[0], rtol=1e-5)

    @requires_cuda
    def test_around_rows(self):
        # an `Around`'s rows a problem build its kernel: three trials a problem, then two (its key and hooks alike)
        x = wp.array(np.array([[0.0, 0.0], [2.0, 0.0]], np.float32), device="cuda:0")  # (costs 0 and 2)
        values = VarValues.from_var(VectorVar(x), VarKey.QPOS_OFFSET)
        term = ConfigurationCost(rest_q=np.zeros(2, np.float32), var_key=VarKey.QPOS_OFFSET)
        ev = FusedEvaluator([term], wp.get_device("cuda:0"), "cost", scored=3)
        ev.build(values)
        for rows in (3, 2):
            costs, around = (
                wp.zeros(2 * rows, device="cuda:0"),
                Around(("none",), rows, None, _NoMoves(), _no_moves, ()),
            )
            ev.evaluate(values, costs, None, zero=True, around=around)
            np.testing.assert_allclose(costs.numpy(), np.repeat([0.0, 2.0], rows), rtol=1e-6)


class _UnfusedConfiguration(ConfigurationCost):
    """A configuration term without device functions: fusing it raises."""

    def compute_weighted_residual_and_jacobian_func(self, state: Any, layout: FusedLayout) -> None:
        return None


@wp.kernel
def _log_entry_rows(x: wp.array2d(dtype=wp.float32), j: int, row: int, out: wp.array2d(dtype=wp.float32)):
    b, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    v = wp.where(i % 2 == 0, 1.0, -1.0) * x[b, j]
    out[b, row + i] = wp.where(v > 0.0, wp.log(v), 0.0)


@wp.kernel
def _log_entry_jacobian(x: wp.array2d(dtype=wp.float32), j: int, row: int, out: wp.array3d(dtype=wp.float32)):
    b, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    v = wp.where(i % 2 == 0, 1.0, -1.0) * x[b, j]
    out[b, row + i, j] = wp.where(v > 0.0, 1.0 / x[b, j], 0.0)


class _LogEntry(FusedCost):
    """Item i: r = log(±x[j]) (+ for even i) where positive, else no row; `local` items whose setup reads x[j]."""

    residual_weight = None
    var_key = VarKey.ACTION

    def __init__(self, j: int, items: int = 1):
        self.j, self.items = j, items

    @property
    def residual_dim(self) -> int:
        return self.items

    def compute_weighted_residual(self, var_values: VarValues, out_residual: Any = None, row_offset: int = 0) -> Any:
        x, B = var_values.get(self.var_key).x, var_values.batch_size
        if out_residual is None:
            out_residual = wp.zeros((B, self.items), dtype=wp.float32, device=x.device)
        wp.launch(_log_entry_rows, (B, self.items), inputs=[x, self.j, row_offset], outputs=[out_residual])
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Any = None, row_offset: int = 0
    ) -> Any:
        x, B = var_values.get(self.var_key).x, var_values.batch_size
        if out_jacobian is None:
            out_jacobian = wp.zeros((B, self.items, x.shape[1]), dtype=wp.float32, device=x.device)
        wp.launch(_log_entry_jacobian, (B, self.items), inputs=[x, self.j, row_offset], outputs=[out_jacobian])
        return out_jacobian

    def get_item_count(self, state: Any, width: int) -> int:
        return self.items

    def get_shared_memory(self, state: Any, layout: FusedLayout) -> Tuple[int, int]:
        return layout.item_rows_memory(self.items)

    def fused_args(self, state: Any, layout: FusedLayout) -> _KeptArgs:
        return _KeptArgs()

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        return (self.j, self.items)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        J, N = static

        def setup(p: _KeptArgs, k: Any):
            x, _ = entry(k, J)
            return x

        def scan(p: _KeptArgs, k: Any, x: float, i: int, v: Any):
            sign = wp.where(i % 2 == 0, 1.0, -1.0)
            return sign * x > 0.0, wp.vec4(sign * x, sign, 0.0, 0.0), wp.vec4(0.0)

        def row(p: _KeptArgs, k: Any, i: int, a: wp.vec4, b: wp.vec4, v: Any):  # (rejected: log 0, 0 / 0)
            return wp.log(float(a[0])), wp.where(k.thread == J, k.mask, 0.0) * a[1] / a[0]

        return layout.item_rows(setup, scan, row, N, _KeptArgs, static, local=True)


_ELEMENT = wp.constant(wp.vec4(2.0, -0.5, 0.25, 0.125))  # element e: Σ c_m x[e + m] - 0.1 e, m < 4


@wp.kernel
def _element_rows(x: wp.array2d(dtype=wp.float32), row: int, out: wp.array2d(dtype=wp.float32)):
    b, e = wp.tid()  # pyright: ignore[reportAssignmentType]
    c, r = _ELEMENT, -0.1 * float(e)
    for m in range(4):
        if e + m < x.shape[1]:
            r += c[m] * x[b, e + m]
    out[b, row + e] = r


@wp.kernel
def _element_jacobian(x: wp.array2d(dtype=wp.float32), row: int, out: wp.array3d(dtype=wp.float32)):
    b, e = wp.tid()  # pyright: ignore[reportAssignmentType]
    c = _ELEMENT
    for m in range(4):
        if e + m < x.shape[1]:
            out[b, row + e, e + m] = c[m]


class _Elements(FusedCost):
    """Element e's row Σ c_m x[e + m] - 0.1 e on a `VectorVar`, fused through `add_quadratic`'s element rows."""

    residual_weight = None
    var_key = VarKey.ACTION

    @property
    def residual_dim(self) -> int:
        return 64

    def compute_weighted_residual(self, var_values: VarValues, out_residual: Any = None, row_offset: int = 0) -> Any:
        x, B = var_values.get(self.var_key).x, var_values.batch_size
        if out_residual is None:
            out_residual = wp.zeros((B, x.shape[1]), dtype=wp.float32, device=x.device)
        wp.launch(_element_rows, (B, x.shape[1]), inputs=[x, row_offset], outputs=[out_residual])
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Any = None, row_offset: int = 0
    ) -> Any:
        x, B = var_values.get(self.var_key).x, var_values.batch_size
        if out_jacobian is None:
            out_jacobian = wp.zeros((B, x.shape[1], x.shape[1]), dtype=wp.float32, device=x.device)
        wp.launch(_element_jacobian, (B, x.shape[1]), inputs=[x, row_offset], outputs=[out_jacobian])
        return out_jacobian

    def fused_args(self, state: Any, layout: FusedLayout) -> _KeptArgs:
        return _KeptArgs()

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        own, aq, NQ = layout.own(), layout.add_quadratic(), layout.num_entries

        def func(p: _KeptArgs, x: VectorVar.Fused, s: layout.Sums) -> layout.Sums:
            en, _q = own(x, 0)
            e, c = en.index, _ELEMENT
            r, g, h = -0.1 * float(e), wp.vec4(), wp.mat44()
            for m in range(4):  # (every lane alike: `entry`'s shuffles)
                v, _dv = entry(x, wp.min(e + m, NQ - 1))
                r += wp.where(e + m < NQ, c[m] * v, 0.0)
            for m in range(4):
                if e + m < NQ and en.on != 0:
                    g[m] = c[m] * r
                    for n in range(m, 4):
                        h[m, n] = wp.where(e + n < NQ, c[m] * c[n], 0.0)
            s = aq(s, x, en, g, h)
            return aq(s, x, en, wp.where(en.on != 0, r * r, 0.0))

        return func


@wp.kernel
def _sum_row(x: wp.array2d(dtype=wp.float32), row: int, out: wp.array2d(dtype=wp.float32)):
    b = wp.tid()
    r = float(-1.0)
    for e in range(x.shape[1]):
        r += x[b, e]
    out[b, row] = r


@wp.kernel
def _sum_jacobian(x: wp.array2d(dtype=wp.float32), row: int, out: wp.array3d(dtype=wp.float32)):
    b, e = wp.tid()  # pyright: ignore[reportAssignmentType]
    out[b, row, e] = 1.0


class _Sum(FusedCost):
    """One row Σ x - 1, its JᵀJ through `add_quadratic`'s pairs (each entry its whole row): a vector's or joints'."""

    residual_weight = None

    def __init__(self, key: Any):
        self.var_key = key  # (`VarKey.ROBOT`: a fixed-base robot's joints, on the CPU's one lane)

    @property
    def residual_dim(self) -> int:
        return 1

    def _x(self, var_values: VarValues) -> wp.array:
        v = var_values.get(self.var_key)
        return v.q if self.var_key == VarKey.ROBOT else v.x

    def compute_weighted_residual(self, var_values: VarValues, out_residual: Any = None, row_offset: int = 0) -> Any:
        x, B = self._x(var_values), var_values.batch_size
        if out_residual is None:
            out_residual = wp.zeros((B, 1), dtype=wp.float32, device=x.device)
        wp.launch(_sum_row, B, inputs=[x, row_offset], outputs=[out_residual])
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Any = None, row_offset: int = 0
    ) -> Any:
        x, B = self._x(var_values), var_values.batch_size
        if out_jacobian is None:
            out_jacobian = wp.zeros((B, 1, x.shape[1]), dtype=wp.float32, device=x.device)
        wp.launch(_sum_jacobian, (B, x.shape[1]), inputs=[x, row_offset], outputs=[out_jacobian])
        return out_jacobian

    def fused_args(self, state: Any, layout: FusedLayout) -> _KeptArgs:
        return _KeptArgs()

    def fused_static(self, state: Any, layout: FusedLayout) -> tuple:
        return (self.var_key == VarKey.ROBOT,)

    def fused_residuals(self, layout: FusedLayout, static: tuple) -> Callable:
        own, aq, NQ, OWNED = layout.own(), layout.add_quadratic(), layout.num_entries, layout.owned
        if static[0]:

            def joints(
                p: _KeptArgs,
                x: RobotState.Fused,
                s: layout.Sums,
                shared_vec4: layout.shared_vec4,
                shared_int: layout.shared_int,
            ) -> layout.Sums:
                r = float(-1.0)
                for o in range(wp.static(OWNED)):  # (the CPU's lane: every entry its own)
                    _en, q = own(x, o)
                    r += q
                s = aq(s, x, RES, RES, r * r)
                for o in range(wp.static(OWNED)):
                    en, _q = own(x, o)
                    s = aq(s, x, en, RES, r)
                    for j in range(NQ):
                        s = aq(s, x, en, Entry(index=j, frame=0, on=1, part=0, parts=1), 1.0, shared_vec4)
                return s

            return joints

        def vector(
            p: _KeptArgs,
            x: VectorVar.Fused,
            s: layout.Sums,
            shared_vec4: layout.shared_vec4,
            shared_int: layout.shared_int,
        ) -> layout.Sums:
            en, _q = own(x, 0)
            r = float(-1.0)
            for j in range(NQ):  # (every lane alike: `entry`'s shuffles)
                v, _dv = entry(x, j)
                r += v
            s = aq(s, x, en, wp.where(x.thread == 0, r * r, 0.0))
            s = aq(s, x, en, RES, r)
            for j in range(NQ):  # (every lane: a pair shuffles its column's mask)
                s = aq(s, x, en, Entry(index=j, frame=0, on=1, part=0, parts=1), 1.0, shared_vec4)
            return s

        return vector


@wp.struct
class _NoMoves:
    clamp: int  # (`AROUND_FIELDS`)
    clamp_lims: wp.array2d(dtype=wp.float32)


def _no_moves(x: Any) -> Tuple[Callable, Callable]:
    """An `Around`'s hooks that leave each row's values as loaded."""

    def before(m: _NoMoves, v: x.Row) -> x.Row:
        return v

    def after(m: _NoMoves, v: x.Row):
        pass

    return before, after


class TestFusedSeveralVars:
    """Several variables with tangents: no device functions as one, so fusing them raises."""

    @requires_cuda
    @pytest.mark.parametrize("offset", ["joints", "mount"])
    def test_offsets_raise(self, offset: str):
        # hand-eye 05: a camera pose and joint offsets (or a mount pose); a fused prior on each
        from robokit.lie.se3 import SE3Var

        rng, B = np.random.default_rng(0), 16
        pose = np.tile(np.array([0.1, -0.2, 1.5, 1.0, 0.0, 0.0, 0.0], np.float32), (B, 1))
        pose[:, :3] += rng.normal(0, 0.05, (B, 3)).astype(np.float32)
        pose[:, 3:] += rng.normal(0, 0.1, (B, 4)).astype(np.float32)
        pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
        rest = np.array([[0.12, -0.18, 1.45, 0.98, 0.1, 0.0, 0.17]], np.float32)
        rest[:, 3:] /= np.linalg.norm(rest[:, 3:])
        key = VarKey.QPOS_OFFSET if offset == "joints" else VarKey.MOUNT_OFFSET
        x, rest_x = rng.normal(0, 0.05, (B, 7)).astype(np.float32), rng.normal(0, 0.1, 7).astype(np.float32)

        def var() -> VarValues:
            camera = SE3Var(wp.array(pose, dtype=wp_vec7))
            if offset == "joints":
                return VarValues({VarKey.ROBOT: camera, key: VectorVar(wp.array(x))})
            return VarValues({VarKey.ROBOT: camera, key: SE3Var(wp.array(np.flip(pose, 0).copy(), dtype=wp_vec7))})

        def pose_prior(cls: type, weights: List[float], var_key: Any = VarKey.ROBOT) -> ConfigurationCost:
            T_rest = wp.array(rest, dtype=wp_vec7)
            return cls(T_world_base_rest=T_rest, base_weight=weights, include_joints=False, var_key=var_key)

        def terms() -> list:
            if offset == "joints":
                prior = ConfigurationCost(rest_q=rest_x, weight=3.0, var_key=key)
            else:
                prior = pose_prior(ConfigurationCost, [2.0] * 6, key)
            return [
                pose_prior(ConfigurationCost, [1.0, 2.0, 3.0, 1.0, 1.0, 2.0]),
                prior,
            ]

        with pytest.raises(ValueError, match="no variable"):
            FusedLM(terms(), LMOptimizerConfig(max_iter=6, lm_lambda=1e-2)).solve(var())


def _contact_problem(B: int, switch_probability: float) -> Tuple[Callable[[], list], Callable[[], VarValues]]:
    """As grasp/02 on a panda: three of six link points pulled to a floor and balanced, the robot and its contacts."""
    robot, links, targets, state = _problem("panda", B)
    points = np.array([[0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03], [-0.03, 0, 0], [0, -0.03, 0], [0, 0, -0.03]])
    on = np.array([links[i % len(links)] for i in range(6)])

    def terms() -> list:
        floor = trimesh.creation.box((4.0, 4.0, 0.2)).apply_translation((0, 0, -0.1))
        scene = WarpScene(1, "cuda:0").add("mesh", [floor])
        kw: Dict[str, Any] = {"robot": robot, "warp_meshes": scene, "num_contact_points": 3}
        distance = SceneDistanceCost(**kw, points_var_key=VarKey.CONTACTS, weight=1.0, residual_mode="abs")
        closure = ForceClosureCost(**kw, points_var_key=VarKey.CONTACTS, weight=1.0, distance_term=distance)
        return [PositionCost(robot, links, wp.clone(targets), weight=10.0), distance, closure]

    def values() -> VarValues:
        contacts = ContactVar(points, on, B, 3, switch_probability, seed=1, device="cuda:0")
        return VarValues({VarKey.ROBOT: state(), VarKey.CONTACTS: contacts})

    return terms, values


class TestFusedAnnealedGD:
    """`FusedAnnealedGD` as `AnnealedGDOptimizer`: the same RMSProp proposals, Metropolis draws and contact redraws."""

    @requires_cuda
    @pytest.mark.parametrize("graph", ["none", "iter"])
    def test_matches_unfused(self, graph: str):
        # Rosenbrock (02_solvers), its steps large enough that Metropolis rejects some: the iterates, step for step
        _, task, values = _vector_problem("02_solvers", 37)
        fields: Dict[str, Any] = {"learning_rate": 0.05, "starting_temperature": 0.5, "cuda_graph_mode": graph}
        for iters in (1, 5, 50):
            out = []
            for fused in (False, True):
                var = values()
                cls = FusedAnnealedGD if fused else AnnealedGDOptimizer
                opt = cls([task], AnnealedGDConfig(max_iter=iters, early_stopping_interval=0, **fields), "cuda:0")
                _, costs = opt.solve(var)
                out.append((opt, costs.numpy(), next(iter(var.values())).x.numpy()))
            (_, c_base, x_base), (opt, c_fu, x_fu) = out
            assert opt.fused
            np.testing.assert_allclose(c_fu, c_base, rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(x_fu, x_base, atol=1e-4)

    @requires_cuda
    @pytest.mark.parametrize("kind", ["anneal", "gd"])
    def test_contact_redraws(self, kind: str):
        # as grasp/02: each step also redraws the contacts with probability 0.5, kept or reverted with it (GD keeps all)
        terms, values = _contact_problem(16, 0.5)
        out = []
        for fused in (False, True):
            var = values()
            fields: Dict[str, Any] = {"max_iter": 10, "learning_rate": 0.002, "early_stopping_interval": 0}
            if kind == "anneal":
                opt = (FusedAnnealedGD if fused else AnnealedGDOptimizer)(terms(), AnnealedGDConfig(**fields), "cuda:0")
            else:
                opt = GDOptimizerConfig(**fields, fused=fused).build(terms(), "cuda:0")
            _, costs = opt.solve(var)
            out.append((opt, costs.numpy(), var.get(VarKey.ROBOT).q.numpy(), var.get(VarKey.CONTACTS).indices.numpy()))
        (_, c_base, q_base, i_base), (opt, c_fu, q_fu, i_fu) = out
        assert opt.fused
        np.testing.assert_array_equal(i_fu, i_base)
        assert np.mean(np.abs(c_fu - c_base) <= 1e-3 * c_base + 1e-5) >= 0.9
        assert np.mean(np.abs(q_fu - q_base).max(1) <= 1e-3) >= 0.9

    @requires_cuda
    def test_moving_data_launches(self):
        # contacts that redraw on integrate: LM's own launches move them, the fused kernel its terms, as unfused LM
        terms, values = _contact_problem(4, 0.5)
        out = []
        for fused in (False, True):
            var = values()
            opt = LMOptimizerConfig(max_iter=2, fused=fused).build(terms(), "cuda:0")
            _, costs = opt.solve(var)
            out.append((opt, costs.numpy(), var.get(VarKey.CONTACTS).indices.numpy()))
        (_, c_base, i_base), (opt, c_fu, i_fu) = out
        assert opt.fused
        assert opt._step_launches
        np.testing.assert_array_equal(i_fu, i_base)
        np.testing.assert_allclose(c_fu, c_base, rtol=1e-3, atol=1e-5)


def _doc_examples(tmp: Path) -> List[Any]:
    """The Fusion section's examples (`docs/concepts/optimization.md`), as written: a module each, in tab order."""
    text = (Path(__file__).parents[2] / "docs" / "concepts" / "optimization.md").read_text()
    section = text.split("## Fusion\n", 1)[1].split("\n## ", 1)[0]
    modules = []
    for i, code in enumerate(re.findall(r"```py\n(.*?)```", section, re.DOTALL)):
        (tmp / f"fusion_doc_{i}.py").write_text(code)
        spec = importlib.util.spec_from_file_location(f"fusion_doc_{i}", tmp / f"fusion_doc_{i}.py")
        module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)  # (Warp looks its module up)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


class TestFusedDocs:
    """The Fusion section's examples run as written, fused as their unfused twins (the example's, `PositionCost`'s)."""

    @requires_cuda
    @pytest.mark.parametrize("kind", ["lm", "gd"])
    def test_minimal(self, tmp_path: Path, kind: str):
        doc, example = _doc_examples(tmp_path)[0], _example("01_rosenbrock")

        class Rosenbrock(doc.Rosenbrock, example.RosenbrockCost):  # the doc's fused function, the example's residual
            pass

        x = (np.array([-1.2, 1.0]) + 0.2 * np.random.default_rng(0).standard_normal((37, 2))).astype(np.float32)
        base, ccls, fu, fields = {
            "lm": (LMOptimizer, LMOptimizerConfig, FusedLM, {}),
            "gd": (*_FIRST_ORDER["gd"][:-2], {"learning_rate": 1e-3}),
        }[kind]
        out = []
        for cls in (base, fu):
            var = VarValues.from_var(VectorVar(wp.array(x, dtype=wp.float32, device="cuda:0")), Rosenbrock.var_key)
            opt = cls([Rosenbrock()], ccls(fused=cls is fu, max_iter=3, early_stopping_interval=0, **fields), "cuda:0")
            out.append((opt, opt.solve(var)[1].numpy(), next(iter(var.values())).x.numpy()))
        (_, c_base, x_base), (opt, c_fu, x_fu) = out
        assert opt.fused
        np.testing.assert_allclose(c_fu, c_base, rtol=1e-3, atol=1e-6)
        np.testing.assert_allclose(x_fu, x_base, atol=1e-3)

    @requires_cuda
    @pytest.mark.parametrize("name", ["g1", "g1_inspire"])
    def test_robot(self, tmp_path: Path, name: str):
        # fixed base, floating base, and past a warp (G1 with Inspire hands: 64 threads, mimic joints)
        doc = _doc_examples(tmp_path)[1]

        class Retarget(doc.Retarget, PositionCost):  # the doc's fused function, PositionCost's residual
            pass

        def make_terms(robot: Robot, links: List[int], targets: wp.array) -> list:
            task = Retarget(robot, links, wp.clone(targets), weight=10.0)
            task.link = wp.array(links, dtype=wp.int32, device=targets.device)
            task.target = wp.from_numpy(targets.numpy()[..., :3].copy(), dtype=wp.vec3, device=targets.device)
            return [task]

        if name != "g1_inspire":
            fused_matches_unfused(name, make_terms)
            return
        robot = Robot.load(str(g1_inspire.URDF_PATH))
        names = ("hand_base_link", "thumb_proximal_base", "index_proximal")
        links = [robot.spec.link_names.index(s + n) for s in ("L_", "R_") for n in names]
        rng, lim = np.random.default_rng(0), robot.spec.actuated_joint_limits
        q_true = (lim[:, 0] + (lim[:, 1] - lim[:, 0]) * rng.uniform(0.2, 0.8, (37, len(lim)))).astype(np.float32)
        q0 = (q_true + 0.1 * rng.normal(size=q_true.shape)).astype(np.float32)
        targets = wp.from_numpy(robot.forward_kinematics_numpy(q_true)[:, links], dtype=wp_vec7)
        out = []
        for cls in (LMOptimizer, FusedLM):
            st = robot.state(q=wp.from_numpy(q0, dtype=wp.float32))
            cfg = LMOptimizerConfig(fused=cls is FusedLM, max_iter=1, lm_lambda=1e-2)
            opt = cls(make_terms(robot, links, targets), cfg)
            out.append((opt, opt.solve(VarValues({VarKey.ROBOT: st}))[1].numpy(), st.q.numpy()))
        (_, c_base, q_base), (fused, c_fu, q_fu) = out
        assert fused.fused
        assert fused._fused._width == 64
        np.testing.assert_allclose(c_fu, c_base, rtol=1e-2, atol=1e-6)
        np.testing.assert_allclose(q_fu, q_base, atol=1e-3)


class TestFusedMovedSpheres:
    @requires_cuda
    @pytest.mark.parametrize("kind", ["scene", "self", "trajectory", "trajectory_self"])
    def test_moved_after_a_solve(self, kind: str):
        """A sphere moved after a solve (`set_collision_spheres`) reaches the next fused solve, as the unfused one's."""
        device, B, F = "cuda:0", 4, 5
        spec = _robot("panda").spec
        link = int(spec.collision_spheres_link_indices[-1])  # its last link: one more sphere, 2 m off at first
        far = [0.0, 0.0, 2.0 + 0.1 * len(kind)]  # (a spec each: caches keyed by spec stay apart)
        spec = replace(
            spec,
            local_collision_sphere_centers=np.r_[spec.local_collision_sphere_centers, [far]],
            collision_sphere_radii=np.r_[spec.collision_sphere_radii, 0.3],
            collision_spheres_link_indices=np.r_[spec.collision_spheres_link_indices, link].astype(np.int32),
        )
        robot, frames = Robot(spec), kind.startswith("trajectory")
        mid = spec.midrange_q.astype(np.float32)
        q = (mid + np.random.default_rng(0).normal(0, 0.1, (B, *[F] * frames, len(mid)))).astype(np.float32)
        state = robot.state(q=wp.array(q, dtype=wp.float32, device=device))
        robot.forward_kinematics(state)
        pose = np.eye(4, dtype=np.float32)  # a box 15 cm off the link, the first problem's
        pose[:3, 3] = state.T_world_link.numpy().reshape(-1, spec.num_links, 7)[0, link, :3] + [0.15, 0.0, 0.0]
        scene = WarpScene(1, device).add("box", [[0.03] * 3], poses=wp.array(pose[None], dtype=wp.mat44, device=device))
        terms = {
            "scene": lambda: SceneCollisionCost(robot, scene, weight=1.0, margin=0.02),
            "self": lambda: SelfCollisionCost(robot, weight=1.0, margin=0.01),
            "trajectory": lambda: TrajectoryCollisionCost(robot, scene, F, 2.0, 0.02),
            "trajectory_self": lambda: TrajectorySelfCollisionCost(robot, F, weight=2.0, margin=0.01),
        }
        cfg = GDOptimizerConfig(max_iter=2, learning_rate=1e-4, early_stopping_interval=0)
        opts = [cls([terms[kind]()], cfg) for cls in (GDOptimizer, FusedGD)]
        costs = []
        for moved in (False, True):
            if moved:  # at the link, wider: into the box and the arm's other links
                centers, radii = spec.local_collision_sphere_centers.copy(), spec.collision_sphere_radii.copy()
                centers[-1], radii[-1] = 0.0, 0.35
                spec.set_collision_spheres(centers, radii, device)
            v = [VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))}) for _ in opts]
            costs.append([opt.solve(x)[1].numpy() for opt, x in zip(opts, v)])
        assert opts[1].fused
        for unfused, fused in costs:
            np.testing.assert_allclose(fused, unfused, rtol=1e-4, atol=1e-6)
        assert costs[1][0][0] > costs[0][0][0]  # (the moved sphere's rows)

    @requires_cuda
    @pytest.mark.parametrize("kind", ["scene", "trajectory"])
    @pytest.mark.parametrize("penalty", ["smooth", "plain", "surface_distance"])
    def test_off_after_a_solve(self, kind: str, penalty: str):
        """A sphere turned off after a solve (radius -1e9) adds nothing to the next, fused or not, in every penalty."""
        device, B, F = "cuda:0", 4, 5
        spec = _robot("panda").spec
        link = int(spec.collision_spheres_link_indices[-1])  # its last link: one more sphere, in a box
        spec = replace(
            spec,
            local_collision_sphere_centers=np.r_[spec.local_collision_sphere_centers, [[0.0, 0.0, 0.0]]],
            collision_sphere_radii=np.r_[spec.collision_sphere_radii, 0.35],
            collision_spheres_link_indices=np.r_[spec.collision_spheres_link_indices, link].astype(np.int32),
        )
        robot, frames, n = Robot(spec), kind == "trajectory", len(spec.collision_sphere_radii)
        mid = spec.midrange_q.astype(np.float32)
        q = (mid + np.random.default_rng(0).normal(0, 0.1, (B, *[F] * frames, len(mid)))).astype(np.float32)
        state = robot.state(q=wp.array(q, dtype=wp.float32, device=device))
        robot.forward_kinematics(state)
        pose = np.eye(4, dtype=np.float32)  # a box 15 cm off the link, the first problem's
        pose[:3, 3] = state.T_world_link.numpy().reshape(-1, spec.num_links, 7)[0, link, :3] + [0.15, 0.0, 0.0]
        scene = WarpScene(1, device).add("box", [[0.03] * 3], poses=wp.array(pose[None], dtype=wp.mat44, device=device))

        def term(spheres: Any) -> Any:
            if kind == "scene":
                return SceneCollisionCost(
                    robot, scene, weight=1.0, margin=0.02, sphere_indices=spheres, penalty=penalty
                )
            return TrajectoryCollisionCost(robot, scene, F, 2.0, 0.02, sphere_indices=spheres, penalty=penalty)

        cfg = GDOptimizerConfig(max_iter=2, learning_rate=1e-4, early_stopping_interval=0)
        # its sphere off, fused and not; then a term without it (unfused): the same
        opts = [GDOptimizer([term(None)], cfg), FusedGD([term(None)], cfg), GDOptimizer([term(np.arange(n - 1))], cfg)]
        costs = []
        for off in (False, True):
            if off:
                spec.set_collision_spheres(
                    spec.local_collision_sphere_centers, np.r_[spec.collision_sphere_radii[:-1], -1e9], device
                )
            v = [VarValues({VarKey.ROBOT: robot.state(q=wp.array(q, dtype=wp.float32, device=device))}) for _ in opts]
            costs.append([opt.solve(x)[1].numpy() for opt, x in zip(opts, v)])
        assert opts[1].fused
        assert costs[0][0][0] > costs[0][2][0]  # (on: its rows)
        for c in costs[1]:
            np.testing.assert_allclose(c, costs[1][2], rtol=1e-4, atol=1e-6)
