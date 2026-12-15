"""Robot specifications and solver settings for hand retargeting."""

from dataclasses import dataclass, field, replace
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.costs.sparse.trajectory_position_cost import TrajectoryPositionCost
from robokit.costs.sparse.trajectory_retargeting_cost import TrajectoryRetargetingCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.optimizer import Context, ResidualCost
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.sampler import RobertsSamplerConfig
from robokit.robo import Robot
from robokit.utils.ee_coord_utils import MANO_RIGHT_HAND_COORD_SPEC, HandCoordinateSpec
from robokit.xform.numpy import quaternion_to_matrix


_Correspondence = Tuple[str, str, str, str]  # origin link, task link, origin target, task target


def _online_solver(
    iters: Tuple[int, int, int] = (6, 10, 0), widths: Tuple[int, int, int] = (16, 4, 1)
) -> PopulationSolverConfig:
    damping = (1e-1, 1e-2, 1e-2)
    return PopulationSolverConfig(
        stages=[Stage(n, w, LMOptimizerConfig(lm_lambda=d)) for n, w, d in zip(iters, widths, damping)],
        cuda_graph_mode="full",
    )


def _offline_solver() -> LMOptimizerConfig:
    return LMOptimizerConfig(
        linear_solver="cg",
        lm_lambda=0.5,
        max_iter=25,
        lambda_factor=2.0,
        lambda_min=1e-6,
        lambda_max=1e6,
        cuda_graph_mode="full",
    )


class HandContext(Context):
    """Hand term-template values as per-solve buffers: `(batch, ...)` online, `(batch, frames, ...)` offline."""

    POINTS = 0
    """Point targets in `spec.target_names` order."""
    VECTORS = 1
    """Online vector targets `(batch, targets * targets, 3)`, one row per ordered target pair."""
    DIRECTIONS = 2
    """Online direction targets `(batch, targets * targets, 3)`, one row per ordered target pair."""
    PREVIOUS_STATE = 3
    """The previous frame's solution (online)."""
    REST_Q = 4
    """The spec's rest configuration."""
    REST_MASK = 5
    """Joints a rest term pulls: the hand's own joints on a fixed-base arm, every joint otherwise (trajectory)."""
    TARGET_LINKS = 6
    """Links of the mapped targets (trajectory)."""
    TARGET_POINTS = 7
    """Point indices of the mapped targets (trajectory)."""
    PAIRS = 8
    """Retargeting pairs over the mapped targets: adjacent chain targets and the root (trajectory)."""
    TARGET_SCALES = 9
    """Pairwise target scale of each trajectory (trajectory)."""
    CONTACT_LINKS = 10
    """Links of the contact targets (trajectory)."""
    CONTACT_TARGETS = 11
    """Point indices of the contact targets."""
    ROOT_LINK = 12
    """The link of the root target."""
    ROOT_TARGET = 13
    """Point index of the root target (trajectory)."""
    ROOT_POSE = 14
    """Root target poses, `(batch, 1)` online, `(batch * frames, 1)` trajectory; `solve` then needs `root_quat_wxyz`."""
    REFERENCE_Q = 15
    """The trajectory velocity and acceleration smoothness follow: the anchor when anchored, zero otherwise."""
    CONTACT_POINTS = 16
    """World contact points of the contact targets (trajectory)."""
    CONTACT_MASK = 17
    """Active contacts (trajectory)."""
    LOCAL_CONTACT_POINTS = 18
    """Contact points in each contact link's frame; zero places them at the link origins (trajectory)."""
    SURFACE_CONTACT_MASK = 19
    """Active sphere-surface contacts (trajectory)."""
    CONTACT_SPHERES = 20
    """`spec.contact_sphere_indices`: one collision sphere per contact target (trajectory)."""
    COLLISION_SPHERES = 21
    """Collision spheres of the contact fingers' branches and the palm; empty without a scene."""
    SCENE = 22
    """The caller's collision scene, or None."""
    SCENE_INDICES = 23
    """Each stream's scene (online, offline: `set_scene_indices`), or the caller's mapping or None (trajectory)."""
    VALID_FRAMES = 24
    """Real, unpadded frames `(batch, frames, 1)` (trajectory)."""
    ANCHOR_Q = 25
    """Joint trajectory `(batch * frames, dofs)` a refinement stays near: the init state of `solve_with_contact`."""
    ANCHOR_BASE = 26
    """Base trajectory `(batch * frames,)` a refinement stays near (trajectory)."""
    TARGET_NAMES = 27
    """`spec.target_names`: the order of target rows (online)."""
    TARGET_LINK_NAMES = 28
    """`spec.target_link_names`: the link that tracks each target (online)."""
    FRAME = 29
    """Frames solved since the last reset, a `(1,)` int32 buffer (online)."""
    SCALED_POINTS = 30
    """Point targets scaled about the root target by each stream's target scale, as the vector targets are."""


def _default_online_terms() -> List[ResidualCost]:
    """Track points, link-pair vectors and directions; weights are keyed by target or by correspondence."""
    ctx = HandContext
    return [
        FrameVectorCost(
            targets=ctx.POINTS,
            target_names=ctx.TARGET_NAMES,
            target_links=ctx.TARGET_LINK_NAMES,
            weight={},
            weight_mode="normalized",
            huber_delta=0.02,
            name="positions",
        ),
        FrameVectorCost(
            targets=ctx.VECTORS,
            target_names=ctx.TARGET_NAMES,
            soft_gate_targets=ctx.CONTACT_TARGETS,
            weight={},
            weight_mode="cost",
            huber_on_norm=True,
            name="vectors",
        ),
        FrameVectorCost(
            targets=ctx.DIRECTIONS,
            target_names=ctx.TARGET_NAMES,
            weight={},
            weight_mode="normalized",
            direction_only=True,
            name="directions",
        ),
        # smoothness starts with the second frame of a stream
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, warmup_frames=1, frame=ctx.FRAME, weight=0.0, name="smoothness"),
        ConfigurationCost(rest_q=ctx.REST_Q, weight=0.0, name="rest"),
        PositionLimit(weight=1.0, name="position_limit"),
        SelfCollisionCost(weight=0.0, margin=0.005, name="self_collision"),
    ]


def _default_offline_terms() -> List[ResidualCost]:
    """Track the target points: contact and root positions, root rotation, pairwise shape, and regularizers."""
    ctx = HandContext
    return [
        TrajectoryPositionCost(
            frame_index=ctx.CONTACT_LINKS,
            target_positions=ctx.POINTS,
            target_point_indices=ctx.CONTACT_TARGETS,
            weight=20.0,
            name="positions",
        ),
        TrajectoryPositionCost(
            frame_index=ctx.ROOT_LINK,
            target_positions=ctx.POINTS,
            target_point_indices=ctx.ROOT_TARGET,
            weight=1.0,
            name="root_position",
        ),
        TrajectoryCost(
            RotationCost(frame_index=ctx.ROOT_LINK, T_world_target=ctx.ROOT_POSE, weight=0.2), name="root_rotation"
        ),
        TrajectoryRetargetingCost(
            target_keypoints=ctx.POINTS,
            robot_link_indices=ctx.TARGET_LINKS,
            target_joint_indices=ctx.TARGET_POINTS,
            pair_indices=ctx.PAIRS,
            target_scale=ctx.TARGET_SCALES,
            position_weight=0.5,
            angle_weight=10.0,
            name="retargeting",
        ),
        TrajectorySmoothnessCost(reference_q=ctx.REFERENCE_Q, weight=9.0, name="velocity"),
        TrajectorySmoothnessCost(reference_q=ctx.REFERENCE_Q, weight=2.0, order=2, name="acceleration"),
        TrajectorySmoothnessCost(weight=0.0, base_weight=np.array([10.0] * 3 + [5.0] * 3), name="root_smoothness"),
        TrajectoryCost(PositionLimit(weight=100.0), name="position_limit"),
        TrajectoryCost(ConfigurationCost(rest_q=ctx.REST_Q, weight=0.05, mask=ctx.REST_MASK), name="rest"),
    ]


@dataclass(frozen=True)
class HandSpec:
    """Input topology and reference joint states for one robot hand."""

    floating_base: bool
    """Whether the hand base moves freely (six base DOFs) rather than staying fixed."""
    target_names: Tuple[str, ...]
    """Names of the input points, in input row order."""
    target_link_names: Dict[str, str]
    """The robot link that tracks each mapped target."""
    target_chains: Tuple[Tuple[str, ...], ...]
    """Finger chains of targets, base to tip; offline retargeting pairs adjacent targets."""
    root_target_name: str
    """The target at the hand root (the wrist)."""
    contact_target_names: Tuple[str, ...]
    """Targets that touch objects, usually the fingertips."""
    root_link_coord_spec: HandCoordinateSpec
    """Hand axes in the root link's frame."""
    target_coord_spec: HandCoordinateSpec = MANO_RIGHT_HAND_COORD_SPEC
    """Hand axes of the input points."""
    init_q_by_name: Dict[str, float] = field(default_factory=dict)
    """Initial-guess joint values by joint name."""
    rest_q_by_name: Dict[str, float] = field(default_factory=dict)
    """Rest joint values by joint name; other joints rest at zero."""
    contact_sphere_indices: Tuple[int, ...] = ()
    """One collision sphere per contact target, for sphere-surface contact (trajectory)."""
    extra_links: Dict[str, Tuple[str, Tuple[float, ...]]] = field(default_factory=dict)
    """Fixed links the robot gains, e.g. a scene's sites to track: name -> (parent link, 7D pose in it)."""
    joint_limits_by_name: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    """Actuated joint limits by joint name, replacing the robot's."""
    mimic_by_name: Dict[str, Tuple[str, float, float]] = field(default_factory=dict)
    """Joints the model frees but the hand links: name -> (the actuated joint it follows, multiplier, offset)."""

    def build_robot(self, robot: Robot) -> Robot:
        """`robot` with the extra links it lacks, the joint limits and mimics; `robot` itself when the spec has none.

        Example:
            >>> from robokit.assets.robots.end_effectors import shadow_hand
            >>> robot = Robot.load(str(shadow_hand.URDF_PATH_RIGHT), load_meshes=False)
            >>> spec = HandSpec(
            ...     True,
            ...     ("wrist",),
            ...     {"wrist": "palm_site"},
            ...     (),
            ...     "wrist",
            ...     (),
            ...     shadow_hand.EE_COORD_SPEC_RIGHT,
            ...     extra_links={"palm_site": (robot.link_names[1], (0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0))},
            ... )
            >>> (
            ...     spec.build_robot(robot).link_names[-1],
            ...     spec.build_robot(spec.build_robot(robot)).spec.num_links - robot.spec.num_links,
            ... )
            ('palm_site', 1)
        """
        if not self.extra_links and not self.joint_limits_by_name and not self.mimic_by_name:
            return robot
        spec = robot.spec
        for name, (parent, pose) in self.extra_links.items():
            if name not in spec.link_names:
                T_parent_link = np.eye(4)
                T_parent_link[:3, :3], T_parent_link[:3, 3] = quaternion_to_matrix(np.asarray(pose[3:])), pose[:3]
                spec = spec.add_fixed_link(name, parent, T_parent_link)
        names = spec.actuated_joint_names
        keep = [n for n in names if n not in self.mimic_by_name]  # a built robot's followers are no longer actuated
        act, mimic = spec.actuated_joint_indices.copy(), spec.mimic_actuated_joint_indices.copy()
        multipliers, offsets = spec.mimic_multipliers.copy(), spec.mimic_offsets.copy()
        for j, name in enumerate(spec.joint_names):
            if act[j] >= 0 and name in self.mimic_by_name:
                parent, multipliers[j], offsets[j] = self.mimic_by_name[name]
                act[j], mimic[j] = -1, keep.index(parent)
            elif act[j] >= 0 or mimic[j] >= 0:
                act[j], mimic[j] = (keep.index(names[act[j]]), -1) if act[j] >= 0 else (-1, keep.index(names[mimic[j]]))
        rows = [names.index(n) for n in keep]
        limits = spec.actuated_joint_limits[rows]
        for name, limit in self.joint_limits_by_name.items():
            limits[keep.index(name)] = limit
        spec = replace(spec, actuated_joint_names=keep, actuated_joint_indices=act, mimic_actuated_joint_indices=mimic,
                       mimic_multipliers=multipliers, mimic_offsets=offsets, actuated_joint_limits=limits,
                       actuated_joint_velocity_limits=spec.actuated_joint_velocity_limits[rows],
                       actuated_joint_effort_limits=spec.actuated_joint_effort_limits[rows])  # fmt: skip
        return Robot(spec)


@dataclass
class HandRetargeterOnlineConfig:
    """Frame-level hand-retargeting configuration."""

    terms: List[ResidualCost] = field(default_factory=_default_online_terms)
    """Cost templates built at warmup; `HandContext` lists their inputs."""
    pinch_correspondences: Tuple[_Correspondence, ...] = ()
    """Vector rows whose target shrinks to near zero while their two targets pinch."""
    target_scale: float = 1.0
    """Scale from human to robot hand size applied to vector targets; pinched rows keep their own length."""
    target_ema_alpha: float = 1.0
    """EMA weight of the newest vector and direction targets, in (0, 1]; 1 disables smoothing."""
    output_ema_alpha: float = 1.0
    """EMA weight of the newest output joints, in (0, 1]; 1 disables smoothing."""
    sampler: RobertsSamplerConfig = field(
        default_factory=lambda: RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True)
    )
    """Joint noise around the previous solution; `scale` is a fraction of each joint's range."""
    base_init_sample_range: Tuple[float, float, float] = (0.1, 0.1, 0.0)
    """Per-axis base translation noise (m) around the previous solution of a floating hand."""
    solver: PopulationSolverConfig = field(default_factory=_online_solver)
    """Candidate schedule and LM settings of each frame's solve."""
    fused: bool = True
    """Fuse its solver into kernels (on the CPU when its terms fuse there); False leaves the solver's own."""
    pinch_threshold: float = 0.03
    """Target distance (m) below which a pinch pair latches."""
    pinch_release_threshold: float = 0.05
    """Target distance (m) above which a latched pinch pair releases."""
    reference_origin: Literal["world", "wrist"] = "world"
    """Solve floating hands relative to the target wrist position ("wrist") or in world; I/O frames are unchanged."""

    def add(self, term: ResidualCost, *, name: Optional[str] = None) -> "HandRetargeterOnlineConfig":
        """Append a term, optionally assigning its input role.

        >>> from robokit.costs.dense.configuration_cost import ConfigurationCost
        >>> config = HandRetargeterOnlineConfig(terms=[]).add(ConfigurationCost(weight=0.1), name="rest")
        >>> config.term("rest").weight
        0.1
        """
        if name is not None:
            term.name = name
        if term.name and any(t.name == term.name for t in self.terms):
            raise ValueError(f"Duplicate term name {term.name!r}.")
        self.terms.append(term)
        return self

    def term(self, name: str) -> ResidualCost:
        """Return a named term; raise KeyError when absent.

        >>> from robokit.costs.dense.configuration_cost import ConfigurationCost
        >>> config = HandRetargeterOnlineConfig(terms=[]).add(ConfigurationCost(weight=0.2), name="rest")
        >>> config.term("rest").weight
        0.2
        """
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(f"No term named {name!r}.")


@dataclass
class HandRetargeterOfflineConfig(HandRetargeterOnlineConfig):
    """The online solve's settings, stepped frame by frame over whole clips cut into windows, then smoothed."""

    window: int = 224
    """Frames each window keeps; all windows of all clips step at once."""
    context: int = 16
    """Lead-in frames before each window, cross-faded into the previous window's."""
    sigma: float = 2.5
    """Gaussian smoothing of the solution, in frames; 0 is off."""
    wrist_sigma: float = 0.0
    """Gaussian smoothing of the wrist's targets (the first point, the rotations) before solving, in frames; 0: off."""
    start_iters: int = 0
    """Extra solves of each window's first frame before it steps on, converging it from its start."""


@dataclass
class HandTrajectoryConfig:
    """A whole-trajectory problem: hand tracking, contact tracking and refinement, and full-body hand passes."""

    terms: List[ResidualCost] = field(default_factory=_default_offline_terms)
    """Cost templates of the tracking solve; `HandContext` lists their inputs."""
    target_scale: float = 1.0
    """Scale from human to robot hand size of each trajectory's pairwise targets until `set_target_scales`."""
    optimize_base: bool = True
    """Optimize a floating hand's base trajectory; False keeps the initial one."""
    active_joint_names: Optional[Tuple[str, ...]] = None
    """Joints the solve moves; None moves every joint."""
    locked_prefix_frames: int = 0
    """Leading frames whose joints keep their initial values; base activity follows `optimize_base`."""
    solver: LMOptimizerConfig = field(default_factory=_offline_solver)
    """LM settings of the whole-trajectory solve."""

    def add(self, term: ResidualCost, *, name: Optional[str] = None) -> "HandTrajectoryConfig":
        """Append a term, optionally assigning its input role.

        >>> from robokit.costs.dense.configuration_cost import ConfigurationCost
        >>> config = HandTrajectoryConfig(terms=[]).add(ConfigurationCost(weight=0.1), name="rest")
        >>> config.term("rest").weight
        0.1
        """
        if name is not None:
            term.name = name
        if term.name and any(t.name == term.name for t in self.terms):
            raise ValueError(f"Duplicate term name {term.name!r}.")
        self.terms.append(term)
        return self

    def term(self, name: str) -> ResidualCost:
        """Return a named term; raise KeyError when absent.

        >>> from robokit.costs.dense.configuration_cost import ConfigurationCost
        >>> config = HandTrajectoryConfig(terms=[]).add(ConfigurationCost(weight=0.2), name="rest")
        >>> config.term("rest").weight
        0.2
        """
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(f"No term named {name!r}.")


__all__ = [
    "HandContext",
    "HandRetargeterOfflineConfig",
    "HandRetargeterOnlineConfig",
    "HandSpec",
    "HandTrajectoryConfig",
]
