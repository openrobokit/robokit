"""Humanoid retargeting configs: online, offline and trajectory, each naming its robot, mapping and terms."""

import copy
import inspect
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar, Union

import numpy as np
import yaml

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.floor_cost import FloorCost
from robokit.costs.dense.frame_cost import FrameCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.interaction_mesh_cost import InteractionMeshCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.costs.dense.velocity_limit_cost import VelocityLimitCost
from robokit.costs.sparse.trajectory_limit_cost import TrajectoryLimitCost
from robokit.costs.sparse.trajectory_position_cost import TrajectoryPositionCost
from robokit.costs.sparse.trajectory_self_collision_cost import TrajectorySelfCollisionCost
from robokit.costs.sparse.trajectory_smoothness_cost import TrajectorySmoothnessCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.helpers.humanoid_retargeting.skeletons import SMPLX_SKELETON, HumanSkeleton
from robokit.helpers.ik.config import IKContext, IKSolverConfig
from robokit.opt.gd.optimizer import GDOptimizerConfig
from robokit.opt.lbfgs.optimizer import LBFGSOptimizerConfig
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.lstsq import lstsq_numpy
from robokit.opt.optimizer import Context, Cost, ResidualCost
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.sampler import GaussianSamplerConfig, RobertsSamplerConfig
from robokit.xform.numpy import quaternion_apply, quaternion_raw_multiply


if TYPE_CHECKING:
    from robokit.robo import Robot


def _terms_to_dict(terms: Sequence[Cost]) -> List[dict]:
    """Encode term templates as their class and constructor arguments, read back from the attributes keeping them."""

    def plain(value):
        if isinstance(value, Cost):
            return _terms_to_dict([value])[0]
        if isinstance(value, Enum):
            return _yaml_enum(value)
        if isinstance(value, np.ndarray):
            return {"array": value.tolist(), "dtype": str(value.dtype)}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value

    result = []
    for term in terms:
        if term.robot is not None:
            raise ValueError("Serialize term templates before building them for a robot.")
        stored, parameters = vars(term), {}
        for key in inspect.signature(type(term)).parameters:
            attr = next((a for a in (f"{key}_arg", f"_{key}_arg", f"{key}_input", key, f"_{key}") if a in stored), None)
            if attr is not None and key not in ("robot", "name"):
                parameters[key] = stored[attr]
        result.append({"type": type(term).__name__, "name": term.name, "parameters": plain(parameters)})
    return result


_ENUMS: Dict[str, Any] = {VarKey.__name__: VarKey}  # HumanoidContext joins below


def _yaml_enum(value: Any) -> Any:
    """Encode an enum as its `Enum.MEMBER` string; decode such a string back to the enum."""
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    kind, _, member = value.partition(".") if isinstance(value, str) else ("", "", "")
    return _ENUMS[kind][member] if kind in _ENUMS else value


def _terms_from_dict(entries: List[dict]) -> List[ResidualCost]:
    types, pending = {}, [ResidualCost]
    while pending:  # every term class, by name
        cls = pending.pop()
        types[cls.__name__] = cls
        pending.extend(cls.__subclasses__())

    def value(item):
        if isinstance(item, dict) and set(item) == {"type", "name", "parameters"}:
            return _terms_from_dict([item])[0]
        if isinstance(item, dict) and set(item) == {"array", "dtype"}:
            return np.asarray(item["array"], dtype=item["dtype"])
        if isinstance(item, dict):
            return {key: value(entry) for key, entry in item.items()}
        if isinstance(item, list):
            return [value(entry) for entry in item]
        return _yaml_enum(item)

    return [types[entry["type"]](**value(entry.get("parameters", {})), name=entry["name"]) for entry in entries]


class HumanoidContext(Context):
    """Values the humanoid retargeters give their term templates; arrays are buffers refilled for each solve."""

    TARGET_LINKS = 0
    """Robot links of `link_mapping`, in its order; a template keys named weights by link."""
    TARGETS = 1
    """Target poses of those links, `(batch, links)`; offline one row a window, before `target_overrides`."""
    TARGET_POSITIONS = 2
    """Target positions `(batch, frames, links, 3)` after `target_overrides` (trajectory)."""
    VELOCITY_LIMITS = 3
    """Joint velocity limits: `velocity_limit_override`, else the robot's."""
    STEP = 4
    """`velocity_limit_dt`, the time between frames."""
    PREVIOUS_STATE = 5
    """The previous frame's solution."""
    FRAME = 6
    """Frames solved since the last reset, a `(1,)` int32 buffer (online)."""
    CORRESPONDENCE_ORIGINS = 7
    """Origin links of `correspondence_edges` (online)."""
    CORRESPONDENCE_LINKS = 8
    """Cost links of `correspondence_edges` (online)."""
    VECTORS = 9
    """Human vectors `(batch, edges, 3)` of `correspondence_edges` (online)."""
    SCENE = 10
    """The caller's scene, or None (online)."""
    OVERRIDDEN_TARGETS = 11
    """`TARGETS` after `target_overrides` (offline and trajectory)."""
    HULLS = 12
    """Each link's visual mesh hull, points in its frame `{link: (n, 3)}`, that the floor term keeps above z = 0."""


# each body part's tracking weights, whatever the robot (`links` turns them into its links'); tuned on held-out clips
_POSITION_WEIGHT = 200.0
"""Every mapped link's position weight: its pivot at its human joint."""
_ROTATION_WEIGHT = 70.0
"""Every mapped link's rotation weight: its frame as its human joint's, from both T-poses."""
_HUMAN_SPAN = 0.45
"""A human's length from the root's mapped child to its lowest mapped joint, over their height."""


def _default_online_terms() -> List[ResidualCost]:
    ctx = HumanoidContext
    return [
        FrameCost(
            frame_index=ctx.TARGET_LINKS,
            T_world_target=ctx.TARGETS,
            position_weight=_POSITION_WEIGHT,
            orientation_weight=_ROTATION_WEIGHT,
            name="target",
        ),
        PositionLimit(weight=30.0, residual_mode="exp_barrier", frame=ctx.FRAME, name="position_limit"),
        ConfigurationCost(rest_q="midrange", weight=0.0, name="rest"),
        SmoothnessCost(prev_var=ctx.PREVIOUS_STATE, weight=1.0, base_weight=1.5, name="smoothness"),
        VelocityLimitCost(
            prev_state_var=ctx.PREVIOUS_STATE,
            dt=ctx.STEP,
            velocity_limits=ctx.VELOCITY_LIMITS,
            weight=3.0,
            name="velocity_limit",
        ),
        FrameVectorCost(
            origin_link_indices=ctx.CORRESPONDENCE_ORIGINS,
            task_link_indices=ctx.CORRESPONDENCE_LINKS,
            targets=ctx.VECTORS,
            weight=0.0,
            weight_mode="cost",
            name="correspondence",
        ),
        SceneCollisionCost(scene=ctx.SCENE, weight=0.0, margin=0.02, name="collision"),
        # self-collision penalty over the collision spheres; weight > 0 needs collision_spheres_path
        SelfCollisionCost(weight=0.0, margin=0.01, name="self_collision"),
        # every link's mesh hull over the floor, its deepest point 2 cm up: the targets hold a foot about that far under
        FloorCost(points=ctx.HULLS, weight=1000.0, height=0.02, name="floor"),
    ]


_ENUMS[HumanoidContext.__name__] = HumanoidContext
_IDENTITY_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _default_offline_terms() -> List[ResidualCost]:
    """Track every mapped link's position and rotation, regularized by smoothness, limits and rest."""
    ctx = HumanoidContext
    return [
        PositionCost(
            frame_index=ctx.TARGET_LINKS,
            T_world_target=ctx.OVERRIDDEN_TARGETS,
            weight=_POSITION_WEIGHT,
            name="positions",
        ),
        RotationCost(
            frame_index=ctx.TARGET_LINKS, T_world_target=ctx.TARGETS, weight=_ROTATION_WEIGHT, name="orientations"
        ),
        SmoothnessCost(
            prev_var=ctx.PREVIOUS_STATE, weight=60.0, base_weight=np.array([10.0] * 3 + [5.0] * 3), name="smoothness"
        ),
        PositionLimit(weight=100.0, name="position_limit"),
        ConfigurationCost(rest_q="midrange", weight=1.0, name="rest"),
        ConfigurationCost(
            T_world_base_rest=_IDENTITY_POSE, weight=0.0, base_weight=0.0, include_joints=False, name="base_rest"
        ),
        VelocityLimitCost(
            prev_state_var=ctx.PREVIOUS_STATE,
            dt=ctx.STEP,
            velocity_limits=ctx.VELOCITY_LIMITS,
            weight=0.0,
            name="velocity_limit",
        ),
        SelfCollisionCost(weight=0.0, margin=0.01, name="self_collision"),
        # every link's mesh hull over the floor, its deepest point 1 cm up: the targets hold a foot about that far under
        FloorCost(points=ctx.HULLS, weight=1000.0, height=0.01, hold_weight=3000.0, name="floor"),
    ]


def _default_trajectory_terms() -> List[ResidualCost]:
    """`_default_offline_terms` over whole clips: each term sums over every frame, smoothness and speed couple them."""
    ctx = HumanoidContext
    return [
        TrajectoryPositionCost(
            frame_index=ctx.TARGET_LINKS,
            target_positions=ctx.TARGET_POSITIONS,
            weight=_POSITION_WEIGHT,
            name="positions",
        ),
        TrajectoryCost(
            RotationCost(frame_index=ctx.TARGET_LINKS, T_world_target=ctx.TARGETS, weight=_ROTATION_WEIGHT),
            name="orientations",
        ),
        TrajectorySmoothnessCost(weight=20.0, base_weight=np.array([10.0] * 3 + [5.0] * 3), name="smoothness"),
        TrajectoryCost(PositionLimit(weight=100.0), name="position_limit"),
        TrajectoryCost(ConfigurationCost(rest_q="midrange", weight=1.0), name="rest"),
        TrajectoryCost(
            ConfigurationCost(T_world_base_rest=_IDENTITY_POSE, weight=0.0, base_weight=0.0, include_joints=False),
            name="base_rest",
        ),
        # every link's mesh hull over the floor, its deepest point 2 cm up: the targets hold a foot about that far under
        TrajectoryCost(FloorCost(points=ctx.HULLS, weight=1000.0, height=0.02), name="floor"),
        TrajectoryLimitCost(
            order=1, upper=ctx.VELOCITY_LIMITS, dt=ctx.STEP, stencil="forward", weight=0.0, name="velocity_limit"
        ),
        TrajectorySelfCollisionCost(weight=0.0, margin=0.01, name="self_collision"),
    ]


@dataclass
class LinkMapping:
    """The human joint a robot link tracks, and the link target's offsets from it."""

    human_joint: str
    """Human joint whose pose drives the link's target."""
    position_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    """Position offset `(3,)` of the target, in the target frame."""
    rotation_offset: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    """Rotation `(4,)` wxyz from the human joint frame to the target frame; zero means identity."""


@dataclass
class CorrespondenceEdge:
    """Drive the robot link vector toward the corresponding human joint vector each frame."""

    origin_link: str
    """Robot link at the vector's origin."""
    task_link: str
    """Robot link at the vector's tip."""
    origin_joint: str
    """Human joint at the target vector's origin."""
    task_joint: str
    """Human joint at the target vector's tip."""


@dataclass
class TargetArrays:
    """Per-target inputs to `compute_targets_kernel`, resolved from a config's `link_mapping`."""

    joint_indices: np.ndarray
    """Index `(N,)` of each target's joint in the caller's human joint order."""
    scales: np.ndarray
    """Scale `(N,)` of each target, from `scale_table`."""
    rotation_offsets: np.ndarray
    """Normalized wxyz rotation offsets `(N, 4)`."""
    position_offsets: np.ndarray
    """Position offsets `(N, 3)`."""
    root_joint_index: int
    """Index of the human root joint."""
    root_target_index: int
    """Target index of the root; -1 when the root is not a mapped target."""
    root_scale: float
    """Scale of the root joint."""


def _default_retargeting_solver() -> PopulationSolverConfig:
    return PopulationSolverConfig(
        stages=[
            Stage(4, 16, LMOptimizerConfig(lm_lambda=10.0)),
            Stage(6, 4, LMOptimizerConfig(lm_lambda=1.0)),
            Stage(0, 1),
        ],
        cuda_graph_mode="full",
    )


_Config = TypeVar("_Config", bound="_HumanoidRobotConfig")


@dataclass
class _HumanoidRobotConfig:
    """The robot and what its links track: `links` (and `skeleton`) resolved at load, else `link_mapping` as given."""

    urdf_path: Optional[str] = None
    """Robot URDF, loaded when the retargeter gets no robot."""
    collision_spheres_path: Optional[Union[str, Path]] = None
    """Robot collision spheres, needed by a weighted self-collision term."""
    self_collision_ignore_path: Optional[Union[str, Path]] = None
    """Link pairs the self-collision term also skips (YAML), such as spheres that overlap at rest."""
    links: Dict[str, str] = field(default_factory=dict)
    """Body part (`pelvis`, `spine3`, `left_hip`, ..., `right_wrist`) to its link; empty uses `link_mapping`."""
    skeleton: HumanSkeleton = SMPLX_SKELETON
    """The human's skeleton, for `links`: its joint per part and their T-pose, so offsets need no tuning."""
    human_root_name: str = ""
    """Human joint that places the robot base; empty is the skeleton's first (with `links`: its first mapped joint)."""
    human_height_assumption: float = 1.8
    """Human height in meters when a solve gets no `human_heights`."""
    scale_table: Dict[str, float] = field(default_factory=dict)
    """Target scale per human joint; absent joints use 1.0 (with `links`: the robot's lowest chains over a human's)."""
    link_mapping: Dict[str, LinkMapping] = field(default_factory=dict)
    """Robot link to the human joint it tracks, in target order (with `links`: from both T-poses)."""
    velocity_limit_dt: float = 1.0 / 30.0
    """Time between frames, for the velocity limits (online: and the output clamp)."""
    velocity_limit_override: Optional[Sequence[Union[int, float]]] = None
    """Joint velocity limits in rad/s, replacing the URDF's; None uses the URDF's."""
    joint_limits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    """Joint position limits (rad) replacing the URDF's in the solve only; scores keep the URDF's."""
    terms: List[ResidualCost] = field(default_factory=list)
    """Cost templates; each names its inputs with `HumanoidContext` members."""

    def __post_init__(self) -> None:
        self.human_root_name = self.human_root_name or next(iter(self.skeleton.joints.values()))

    def add(self: "_Config", term: ResidualCost, *, name: Optional[str] = None) -> "_Config":
        """Append a term, optionally assigning its input role.

        >>> from robokit.costs.dense.configuration_cost import ConfigurationCost
        >>> config = HumanoidRetargeterOfflineConfig(terms=[]).add(ConfigurationCost(weight=0.1), name="rest")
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

        >>> HumanoidTrajectoryConfig().term("rest").name
        'rest'
        """
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(f"No term named {name!r}.")

    @property
    def human_joint_names(self) -> Tuple[str, ...]:
        """Return the ordered human joints expected by the solve APIs.

        Example:
            >>> import numpy as np
            >>> config = HumanoidRetargeterOnlineConfig(
            ...     link_mapping={"torso": LinkMapping("spine", np.zeros(3), np.zeros(4))},
            ... )
            >>> config.human_joint_names  # mapped joints first, then the root
            ('spine', 'pelvis')
            >>> from robokit.helpers.humanoid_retargeting.skeletons import SOMA_SKELETON
            >>> HumanoidRetargeterOfflineConfig(links={"left_knee": "knee"}, skeleton=SOMA_SKELETON).human_joint_names
            ('LeftShin',)
        """
        if self.links and not self.link_mapping:  # (one of them the root)
            return tuple(dict.fromkeys(self.skeleton.joints[part] for part in self.links))
        mapping_joints = [entry.human_joint for entry in self.link_mapping.values()]
        edges = (self.correspondence_edges or []) if isinstance(self, HumanoidRetargeterOnlineConfig) else []
        edge_joints = [joint for edge in edges for joint in (edge.origin_joint, edge.task_joint)]
        return tuple(dict.fromkeys([*mapping_joints, self.human_root_name, *edge_joints]))

    def target_arrays(self, human_joint_names: Sequence[str]) -> "TargetArrays":
        """Resolve `link_mapping` in input `human_joint_names` order for both solvers' `compute_targets_kernel` arrays.

        Example:
            >>> import numpy as np
            >>> config = HumanoidRetargeterOnlineConfig(
            ...     link_mapping={
            ...         "torso": LinkMapping("spine", np.zeros(3), np.zeros(4)),
            ...         "hip": LinkMapping("pelvis", np.zeros(3), np.zeros(4)),
            ...     },
            ...     scale_table={"spine": 0.9},
            ... )
            >>> arrays = config.target_arrays(config.human_joint_names)
            >>> arrays.joint_indices.tolist(), arrays.scales.tolist()
            ([0, 1], [0.8999999761581421, 1.0])
            >>> arrays.root_joint_index, arrays.root_target_index
            (1, 1)
            >>> arrays.rotation_offsets[0].tolist()  # zero offset normalizes to identity
            [1.0, 0.0, 0.0, 0.0]
        """
        mapping_joints = [entry.human_joint for entry in self.link_mapping.values()]
        joint_index = {name: i for i, name in enumerate(human_joint_names)}
        rotation_offsets = np.zeros((len(mapping_joints), 4), dtype=np.float32)
        rotation_offsets[:, 0] = 1.0
        position_offsets = np.zeros((len(mapping_joints), 3), dtype=np.float32)
        for i, entry in enumerate(self.link_mapping.values()):
            norm = float(np.linalg.norm(entry.rotation_offset))
            if norm > 1e-6:
                rotation_offsets[i] = entry.rotation_offset / norm
            if np.linalg.norm(entry.position_offset) > 1e-6:
                position_offsets[i] = entry.position_offset
        root_target_index = mapping_joints.index(self.human_root_name) if self.human_root_name in mapping_joints else -1
        return TargetArrays(
            joint_indices=np.array([joint_index[name] for name in mapping_joints], dtype=np.int32),
            scales=np.array([self.scale_table.get(name, 1.0) for name in mapping_joints], dtype=np.float32),
            rotation_offsets=rotation_offsets,
            position_offsets=position_offsets,
            root_joint_index=joint_index[self.human_root_name],
            root_target_index=root_target_index,
            root_scale=float(self.scale_table.get(self.human_root_name, 1.0)),
        )

    def hulls(self, robot: "Robot", points: int = 64) -> Dict[str, np.ndarray]:
        """Each link's visual mesh hull in its frame (its robot's, else `robot`'s): `points` (0: all), lowest first."""
        hulls = {}
        robot = self.load_robot(load_meshes=True) if self.urdf_path is not None else robot
        for name, mesh in robot.spec.get_link_meshes("visual").items():
            hull = np.asarray(mesh.convex_hull.vertices)
            keep = [int(np.argmin(hull[:, 2]))]
            dist = np.linalg.norm(hull - hull[keep[0]], axis=-1)
            for _ in range(min(points, len(hull)) - 1):
                keep.append(int(np.argmax(dist)))
                dist = np.minimum(dist, np.linalg.norm(hull - hull[keep[-1]], axis=-1))
            hulls[name] = hull[keep] if points else hull
        return hulls

    def load_robot(self, load_meshes: bool = False) -> "Robot":
        """Load the config's robot, with its collision spheres when the config names them."""
        from robokit.robo import Robot

        assert self.urdf_path is not None
        return Robot.load(
            str(self.urdf_path),
            load_meshes=load_meshes,
            load_collision_spheres=self.collision_spheres_path is not None,
            collision_spheres_path=self.collision_spheres_path,
            self_collision_ignore_path=self.self_collision_ignore_path,
        )

    def _robot_to_dict(self) -> dict:
        """The robot and mapping fields as YAML values."""
        data: dict = {}
        if self.urdf_path is not None:
            data["urdf_path"] = self.urdf_path
        if self.collision_spheres_path is not None:
            data["collision_spheres_path"] = str(self.collision_spheres_path)
        if self.self_collision_ignore_path is not None:
            data["self_collision_ignore_path"] = str(self.self_collision_ignore_path)
        if self.links:
            data["links"] = dict(self.links)
            skeleton = asdict(self.skeleton).items()  # its per-part names and vectors (as lists)
            data["skeleton"] = {n: {k: v if isinstance(v, str) else list(v) for k, v in m.items()} for n, m in skeleton}
        data.update(
            {
                "human_root_name": self.human_root_name,
                "human_height_assumption": self.human_height_assumption,
                "scale_table": self.scale_table,
                "link_mapping": {
                    robot_link: {
                        "human_joint": m.human_joint,
                        "position_offset": m.position_offset.tolist(),
                        "rotation_offset": m.rotation_offset.tolist(),
                    }
                    for robot_link, m in self.link_mapping.items()
                },
                "velocity_limit_dt": self.velocity_limit_dt,
            }
        )
        if self.velocity_limit_override is not None:
            data["velocity_limit_override"] = np.asarray(self.velocity_limit_override).tolist()
        if self.joint_limits:
            data["joint_limits"] = {name: [float(v) for v in bounds] for name, bounds in self.joint_limits.items()}
        return data


@dataclass
class HumanoidRetargeterOnlineConfig(_HumanoidRobotConfig):
    """A robot's mapping, term templates and per-frame solver, for frames retargeted as they arrive."""

    terms: List[ResidualCost] = field(default_factory=_default_online_terms)
    """Cost templates; each names its inputs with `HumanoidContext` members."""
    correspondence_edges: Optional[List[CorrespondenceEdge]] = None
    """Link vectors the `correspondence` term drives toward human joint vectors; None is off (online only)."""
    interaction_terms: List[ResidualCost] = field(default_factory=list)
    """Interaction-mesh term templates, built at construction so the first frame is set before warmup; empty is off."""
    solver: PopulationSolverConfig = field(default_factory=_default_retargeting_solver)
    """Candidate schedule and optimizers of each frame's solve."""
    fused: bool = True
    """Fuse its solver into kernels (on the CPU when its terms fuse there); False leaves the solver's own."""
    hold_height: float = 0.0
    """An ankle target (`links`) below this height (m) and `hold_speed` is held where it landed; 0 is off."""
    hold_speed: float = 0.3
    """... (m/s); once up, it eases back onto the human's."""
    velocity_clamp_scale: float = 0.6
    """Clamp each output step at this fraction of the velocity limits, the `velocity_limit` term's too; 0 is off."""

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "HumanoidRetargeterOnlineConfig":
        yaml_path = Path(yaml_path)
        with open(yaml_path) as f:
            data = yaml.safe_load(f)

        urdf_path: Optional[str] = None
        if "urdf_path" in data:
            from robokit.assets import fetch

            urdf_path = str(fetch(["robots/**"]) / "robots" / data["urdf_path"])

        config = cls(
            urdf_path=urdf_path,
            human_root_name=data.get("human_root_name", ""),
            human_height_assumption=float(data.get("human_height_assumption", 1.8)),
        )

        config.scale_table = {k: float(v) for k, v in data.get("scale_table", {}).items()}
        config.joint_limits = {k: (float(v[0]), float(v[1])) for k, v in data.get("joint_limits", {}).items()}
        config.links = dict(data.get("links", {}))
        if "skeleton" in data:
            skeleton: Dict[str, Any] = {  # its per-part names and vectors (as tuples)
                n: {k: v if isinstance(v, str) else tuple(v) for k, v in m.items()} for n, m in data["skeleton"].items()
            }
            config.skeleton = HumanSkeleton(**skeleton)

        for robot_link, entry in data.get("link_mapping", {}).items():
            config.link_mapping[robot_link] = LinkMapping(
                human_joint=entry["human_joint"],
                position_offset=np.array(entry["position_offset"], dtype=np.float32),
                rotation_offset=np.array(entry["rotation_offset"], dtype=np.float32),
            )

        if "terms" in data:
            config.terms = _terms_from_dict(data["terms"])
        else:
            config.term("target").position_weight = {
                name: entry.get("position_weight", 0.0) for name, entry in data.get("link_mapping", {}).items()
            }
            config.term("target").orientation_weight = {
                name: entry.get("orientation_weight", 0.0) for name, entry in data.get("link_mapping", {}).items()
            }
            if "position_limit_weight" in data:
                config.term("position_limit").weight = data["position_limit_weight"]
            if "velocity_limit_weight" in data:
                config.term("velocity_limit").weight = data["velocity_limit_weight"]
            if "scene_collision_weight" in data:
                config.term("collision").weight = data["scene_collision_weight"]
            if "scene_collision_margin" in data:
                config.term("collision").margin = data["scene_collision_margin"]
            if "self_collision_weight" in data:
                config.term("self_collision").weight = data["self_collision_weight"]
            if "self_collision_margin" in data:
                config.term("self_collision").margin = data["self_collision_margin"]
            # scalar or per-DOF list
            if "smoothness_weight" in data:
                config.term("smoothness").weight = data["smoothness_weight"]
            if "base_smoothness_weight" in data:
                config.term("smoothness").base_weight = data["base_smoothness_weight"]
            if "rest_weight" in data:
                config.term("rest").weight = data["rest_weight"]
        config.velocity_limit_dt = float(data.get("velocity_limit_dt", config.velocity_limit_dt))
        config.velocity_clamp_scale = float(data.get("velocity_clamp_scale", config.velocity_clamp_scale))
        config.fused = bool(data.get("fused", config.fused))
        if "collision_spheres_path" in data:
            config.collision_spheres_path = data["collision_spheres_path"]
        if "self_collision_ignore_path" in data:
            config.self_collision_ignore_path = data["self_collision_ignore_path"]
        if "self_collision_max_active_pairs" in data:
            config.term("self_collision").max_active_pairs = int(data["self_collision_max_active_pairs"])
        if "velocity_limit_override" in data:
            config.velocity_limit_override = data["velocity_limit_override"]
        # joint-limit residual mode; per-DOF mask weights in [0, 1]
        if "position_limit_mode" in data:
            config.term("position_limit").residual_mode = str(data["position_limit_mode"])
        if "per_dof_limit_mask" in data:
            config.term("position_limit").mask = {k: float(v) for k, v in data["per_dof_limit_mask"].items()}
        # ramp the limit penalty 0 -> full over this many frames (0 = disabled)
        if "limit_warmup_frames" in data:
            config.term("position_limit").warmup_frames = int(data["limit_warmup_frames"])
        if "correspondence_edges" in data:
            config.correspondence_edges = [
                CorrespondenceEdge(
                    origin_link=e["origin_link"],
                    task_link=e["task_link"],
                    origin_joint=e["origin_joint"],
                    task_joint=e["task_joint"],
                )
                for e in data["correspondence_edges"]
            ]
            if "terms" not in data:
                config.term("correspondence").weight = [e.get("weight", 1.0) for e in data["correspondence_edges"]]
        if "interaction_terms" in data:
            config.interaction_terms = _terms_from_dict(data["interaction_terms"])
        elif "interaction" in data:  # legacy YAML
            config.interaction_terms = [
                InteractionMeshCost(
                    robot_link_indices=HumanoidContext.TARGET_LINKS,
                    weight=data["interaction"]["laplacian_weight"],
                    name="interaction",
                )
            ]
        if "solver" in data:
            settings = dict(data["solver"])
            if "stages" not in settings:  # legacy YAML: segment ends, widths and one LM damping value per segment
                ends = [*settings.pop("select_at", []), settings.pop("num_iters", 10)]
                damping = settings.pop("lm_lambda", [10.0] * len(ends))
                settings["stages"] = [
                    {
                        "iters": end - start,
                        "num_candidates": width,
                        "optimizer": {"type": "LMOptimizerConfig", "lm_lambda": float(value)},
                    }
                    for start, end, width, value in zip([0, *ends], ends, settings.pop("num_candidates", [1]), damping)
                ]
            settings.setdefault("cuda_graph_mode", data.get("cuda_graph_mode", "full"))
            config_types = {
                c.__name__: c
                for c in (
                    LMOptimizerConfig,
                    GDOptimizerConfig,
                    LBFGSOptimizerConfig,
                    RobertsSamplerConfig,
                    GaussianSamplerConfig,
                )
            }
            stages = settings["stages"]
            restored = []
            for entry in [stage.get("optimizer") for stage in stages] + list(settings.get("samplers", [])):
                if entry is None:
                    restored.append(None)
                    continue
                options = dict(entry)
                name = options.pop("type")
                if name not in config_types:
                    raise ValueError(f"Unsupported online config type: {name}")
                if name == "LBFGSOptimizerConfig" and "line_search_alphas" in options:
                    options["line_search_alphas"] = tuple(options["line_search_alphas"])
                restored.append(config_types[name](**{key: _yaml_enum(value) for key, value in options.items()}))
            settings["stages"] = [Stage(**{**stage, "optimizer": c}) for stage, c in zip(stages, restored)]
            settings["samplers"] = restored[len(stages) :]
            config.solver = PopulationSolverConfig(**settings)
        elif "cuda_graph_mode" in data:
            config.solver = replace(config.solver, cuda_graph_mode=data["cuda_graph_mode"])

        return config

    def to_dict(self) -> dict:
        solver = asdict(self.solver)
        stages = self.solver.stages
        encoded = []
        for config in [stage.optimizer for stage in stages] + list(self.solver.samplers):
            if config is None:
                encoded.append(None)
                continue
            if not is_dataclass(config) or type(config) not in (
                LMOptimizerConfig,
                GDOptimizerConfig,
                LBFGSOptimizerConfig,
                RobertsSamplerConfig,
                GaussianSamplerConfig,
            ):
                raise ValueError(f"Unsupported online config type: {type(config).__name__}")
            options = {key: _yaml_enum(value) for key, value in asdict(config).items()}
            if any(callable(value) for value in options.values()):
                raise ValueError("Callable optimizer schedules cannot be serialized.")
            encoded.append({"type": type(config).__name__, **options})
        solver["stages"] = [{**stage, "optimizer": c} for stage, c in zip(solver["stages"], encoded)]
        solver["samplers"] = encoded[len(stages) :]
        data = {**self._robot_to_dict(), "velocity_clamp_scale": self.velocity_clamp_scale, "fused": self.fused}
        data["solver"] = solver
        if self.correspondence_edges:
            data["correspondence_edges"] = [
                {
                    "origin_link": e.origin_link,
                    "task_link": e.task_link,
                    "origin_joint": e.origin_joint,
                    "task_joint": e.task_joint,
                }
                for e in self.correspondence_edges
            ]
        if self.interaction_terms:
            data["interaction_terms"] = _terms_to_dict(self.interaction_terms)
        data["terms"] = _terms_to_dict(self.terms)
        return data

    def to_yaml(self, yaml_path: Union[str, Path]):
        data = self.to_dict()
        with open(yaml_path, "w") as f:
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)


@dataclass
class HumanoidRetargeterOfflineConfig(_HumanoidRobotConfig):
    """A robot's mapping and a whole-clip objective minimized frame by frame; defaults hold the lowest mapped links."""

    terms: List[ResidualCost] = field(default_factory=_default_offline_terms)
    """Per-frame term templates, each frame stepping from the previous one's solution; tracking weighted per link."""
    solver: LMOptimizerConfig = field(
        default_factory=lambda: LMOptimizerConfig(
            lm_lambda=1e-4, max_iter=3, lambda_min=1e-6, lambda_max=1e6, rho_min=1e-4, cuda_graph_mode="full"
        )
    )
    """Each frame's step: keep `max_iter` small, every iteration of every frame joins one captured CUDA graph."""
    start_iters: int = 8
    """Steps converging each window onto its first frame, from the robot's midrange."""
    frame_iters: int = 0
    """Solver iterations a frame after each window's start, whose steps keep `solver.max_iter`; 0 is `max_iter`."""
    window: int = 224
    """Frames each window keeps; all windows of all clips step at once."""
    context: int = 16
    """Lead-in frames before each window, cross-faded into the previous window's."""
    sigma: float = 1.75
    """Gaussian smoothing of the solution, in frames; 0 is off."""
    foot_links: Optional[List[str]] = None
    """Feet (links, or `links` parts) on the floor and held at their last moving joint while down; None: the lowest."""
    foot_height: float = 0.05
    """A foot is down while its target is within this height (m) of its clip's and its frame's lowest target ..."""
    foot_speed: float = 0.3
    """... and below this horizontal speed (m/s), the metrics' rule."""

    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "HumanoidRetargeterOfflineConfig":
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        settings = dict(data.pop("solver", {}))
        for key in ("lm_lambda", "max_iter", "lambda_factor", "lambda_min", "lambda_max", "rho_min", "cuda_graph_mode"):
            if key in data:
                value = data.pop(key)
                if key == "cuda_graph_mode" and value == "iter":
                    value = "full"  # legacy offline execution treated iter as full
                if key in settings:
                    raise ValueError(f"Duplicate solver setting: {key}")
                settings[key] = value
        defaults = cls()
        if "terms" in data:
            data["terms"] = _terms_from_dict(data["terms"])
        else:
            if "self_collision_weight" in data:
                defaults.term("self_collision").weight = data.pop("self_collision_weight")
            if "self_collision_margin" in data:
                defaults.term("self_collision").margin = data.pop("self_collision_margin")
            if "joint_smoothness_weight" in data:
                defaults.term("smoothness").weight = data.pop("joint_smoothness_weight")
            if "root_position_smoothness_weight" in data:
                defaults.term("smoothness").base_weight[:3] = data.pop("root_position_smoothness_weight")
            if "root_orientation_smoothness_weight" in data:
                defaults.term("smoothness").base_weight[3:] = data.pop("root_orientation_smoothness_weight")
            if "limit_weight" in data:
                defaults.term("position_limit").weight = data.pop("limit_weight")
            if "rest_weight" in data:
                defaults.term("rest").weight = data.pop("rest_weight")
            if "base_rest_weight" in data:
                defaults.term("base_rest").base_weight = data.pop("base_rest_weight")
            if "velocity_limit_weight" in data:
                defaults.term("velocity_limit").weight = data.pop("velocity_limit_weight")
            data["terms"] = defaults.terms
        data["link_mapping"] = {
            link: LinkMapping(
                e["human_joint"], np.array(e["position_offset"], np.float32), np.array(e["rotation_offset"], np.float32)
            )
            for link, e in data.get("link_mapping", {}).items()
        }
        if "skeleton" in data:
            skeleton: Dict[str, Any] = {  # its per-part names and vectors (as tuples)
                n: {k: v if isinstance(v, str) else tuple(v) for k, v in m.items()} for n, m in data["skeleton"].items()
            }
            data["skeleton"] = HumanSkeleton(**skeleton)
        return cls(**data, solver=replace(defaults.solver, **settings))

    def to_yaml(self, yaml_path: Union[str, Path]):
        data = {
            **self._robot_to_dict(),
            "terms": _terms_to_dict(self.terms),
            "solver": asdict(self.solver),
            "start_iters": self.start_iters,
            "window": self.window,
            "context": self.context,
            "sigma": self.sigma,
            "foot_links": None if self.foot_links is None else list(self.foot_links),
            "foot_height": self.foot_height,
            "foot_speed": self.foot_speed,
        }
        with open(yaml_path, "w") as f:
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)


@dataclass
class HumanoidTrajectoryConfig(_HumanoidRobotConfig):
    """A robot's mapping and a whole-clip objective solved over all frames at once."""

    terms: List[ResidualCost] = field(default_factory=_default_trajectory_terms)
    """Trajectory term templates; tracking weighted per link, self-collision costs O(pairs) per frame."""
    warm_start: IKSolverConfig = field(
        default_factory=lambda: (
            IKSolverConfig(
                optimize_base=True,
                solver=PopulationSolverConfig(stages=[Stage(6, 4, LMOptimizerConfig(lm_lambda=1.5)), Stage(3, 1)]),
            )
            .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
            .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=5.0))
            .add(PositionLimit(weight=30.0))
        )
    )
    """Per-frame IK seeding the trajectory."""
    solver: LMOptimizerConfig = field(
        default_factory=lambda: LMOptimizerConfig(
            linear_solver="cg",
            lm_lambda=0.5,
            max_iter=25,
            lambda_min=1e-6,
            lambda_max=1e6,
            rho_min=1e-4,
            cuda_graph_mode="full",
        )
    )
    """The trajectory solve."""


def _joint_centre(
    robot: "Robot", T: np.ndarray, joints: Sequence[int], link: int, toward: Optional[np.ndarray] = None
) -> np.ndarray:
    """The point nearest the axes of the moving `joints` (else `toward`, default `link`'s origin), in `link`'s frame.

    Args:
        robot: The robot.
        T: Its links' world poses, `(links, 7)`.
        joints: The joints whose axes meet at the point.
        link: The link whose frame the point is in.
        toward: A world point the point is nearest along an axis (one joint) or with no joint.

    Example:
        >>> from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx
        >>> from robokit.robo import Robot
        >>> robot = Robot.load(str(g1_smplx.urdf_path))
        >>> T = robot.forward_kinematics_numpy(
        ...     np.zeros((1, 29), np.float32), np.eye(1, 7, 3, np.float32), device="cpu"
        ... )[0]
        >>> hip = [robot.spec.joint_names.index(f"left_hip_{axis}_joint") for axis in ("pitch", "roll", "yaw")]
        >>> (np.round(_joint_centre(robot, T, hip, robot.spec.link_names.index("left_hip_yaw_link")), 3) + 0.0).tolist()
        [-0.01, 0.0, 0.139]
    """
    spec, parent = robot.spec, list(robot.spec.link_parent_joint_indices)
    A, b = [1e-3 * np.eye(3)], [1e-3 * (T[link, :3] if toward is None else toward)]  # a light pull toward it
    for j in joints:
        if spec.joint_types[j] != 0:  # not fixed
            child = T[parent.index(j)]
            axis = quaternion_apply(child[3:], spec.joint_axes[j])
            P = np.eye(3) - np.outer(axis, axis) / (axis @ axis)  # its distance from the axis
            A, b = [*A, P], [*b, P @ child[:3]]
    return quaternion_apply(T[link, 3:] * [1, -1, -1, -1], lstsq_numpy(np.vstack(A), np.concatenate(b)) - T[link, :3])


def _solve_robot(config: _HumanoidRobotConfig, robot: "Robot") -> Tuple["Robot", int]:
    """The robot rooted at the root target's link (none: as loaded), with `joint_limits`; its own root's link index."""
    from robokit.robo import Robot

    links = [link for link, entry in config.link_mapping.items() if entry.human_joint == config.human_root_name]
    spec = robot.spec.rerooted(links[0]) if links and links[0] != robot.spec.base_link_name else robot.spec
    if config.joint_limits:  # (a new spec: `robot`'s, which scores, keeps the URDF's)
        limits, actuated = spec.joint_limits.copy(), spec.actuated_joint_limits.copy()
        for name, (lower, upper) in config.joint_limits.items():  # within the URDF's
            a, j = spec.actuated_joint_names.index(name), spec.joint_names.index(name)
            limits[j] = actuated[a] = max(lower, actuated[a, 0]), min(upper, actuated[a, 1])
        spec = replace(spec, joint_limits=limits, actuated_joint_limits=actuated)
    solve = robot if spec is robot.spec else Robot(spec)
    return solve, solve.spec.link_names.index(robot.spec.base_link_name)


def _resolve(config: _Config, robot: "Robot") -> _Config:
    """`config` with `links` made its mapping: each link at its pivot, turned as its joint in the human's T-pose.

    Example:
        >>> from robokit.assets.robots.humanoids import booster_t1
        >>> from robokit.robo import Robot
        >>> parts = {"hip": "hip_yaw", "knee": "knee_pitch", "ankle": "ankle_roll", "elbow": "elbow_yaw"}
        >>> links = {"pelvis": "waist_yaw_link", "spine3": "trunk"}
        >>> links.update({f"{s}_{j}": f"{s}_{p}_link" for s in ("left", "right") for j, p in parts.items()})
        >>> config = _resolve(HumanoidRetargeterOfflineConfig(links=links), Robot.load(str(booster_t1.URDF_PATH)))
        >>> round(config.scale_table["left_knee"], 2), config.foot_links, config.human_root_name
        (0.63, ['left_ankle_roll_link', 'right_ankle_roll_link'], 'pelvis')
    """
    if not config.links or config.link_mapping:
        if isinstance(config, HumanoidRetargeterOfflineConfig) and config.foot_links is None:
            return replace(config, foot_links=[])
        return config
    links, skeleton, spec = config.links, config.skeleton, robot.spec
    names, n = spec.link_names, spec.num_actuated_joints
    T = robot.forward_kinematics_numpy(np.zeros((1, n), np.float32), _IDENTITY_POSE[None], device="cpu")[0]
    parent = [int(j) for j in spec.link_parent_joint_indices]  # each link's joint
    chains = []  # each link's joints from the base
    for j in parent:
        chain = []
        while j != -1:
            chain, j = [j, *chain], int(spec.parent_joint_indices[j])
        chains.append(chain)
    index = {part: names.index(link) for part, link in links.items()}
    parts = sorted(links, key=lambda part: len(chains[index[part]]))  # the root's first
    up = {}  # each part's nearest mapped ancestor
    for part in parts:
        c = chains[index[part]]
        above = [q for q in parts if q != part and c[: len(chains[index[q]])] == chains[index[q]]]
        up[part] = max(above, key=lambda q: len(chains[index[q]]), default=None)
    pivot = {}  # each part's pivot in its link's frame: nearest the axes of the joints from its mapped parent link
    for part in parts:
        i = index[part]
        before = chains[index[up[part]]] if up[part] else []
        pivot[part] = _joint_centre(robot, T, chains[i][len(before) :], i)
    for part in parts:  # a link between two mapped ones: along one axis, its pivot is in line with theirs
        below = [q for q in parts if up[q] == part]
        if up[part] and len(below) == 1:
            i, at = (
                index[part],
                [T[index[q], :3] + quaternion_apply(T[index[q], 3:], pivot[q]) for q in (up[part], below[0])],
            )
            pivot[part] = _joint_centre(robot, T, chains[i][len(chains[index[up[part]]]) :], i, (at[0] + at[1]) / 2)
    rest = skeleton.t_world_joint
    turned = T.copy()  # each link with one mapped child turned (with all past it) so its pivots point as the human's
    for part in parts:
        below = [q for q in parts if up[q] == part]
        if len(below) != 1:
            continue
        i, k = index[part], index[below[0]]
        at = turned[i, :3] + quaternion_apply(turned[i, 3:], pivot[part])
        a = turned[k, :3] + quaternion_apply(turned[k, 3:], pivot[below[0]]) - at
        b = np.subtract(rest[below[0]], rest[part])
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        q = np.concatenate([[1 + a @ b], np.cross(a, b)])  # the shortest turn from a to b
        q = np.tile(q / np.linalg.norm(q), (len(names), 1))
        past = [m for m in range(len(names)) if chains[m][: len(chains[i])] == chains[i]]
        turned[past, :3] = at + quaternion_apply(q[past], turned[past, :3] - at)
        turned[past, 3:] = quaternion_raw_multiply(q[past], turned[past, 3:])
    hinges = []  # each part turning on one joint from its mapped parent: the joint, and the human's axis there
    for part in parts:
        moving = [
            j for j in chains[index[part]][len(chains[index[up[part]]]) if up[part] else 0 :] if spec.joint_types[j]
        ]
        if part in skeleton.flex and up[part] and len(moving) == 1:
            hinges.append((moving[0], np.cross(np.subtract(rest[part], rest[up[part]]), skeleton.flex[part])))
    child = [parent.index(j) for j, _ in hinges]
    axes, flex = np.array([spec.joint_axes[j] for j, _ in hinges]).reshape(-1, 3), np.array([a for _, a in hinges])
    flex = flex.reshape(-1, 3) / np.linalg.norm(flex.reshape(-1, 3), axis=-1, keepdims=True)
    mapped = [index[part] for part in parts]
    inverse = turned[mapped, 3:] * [1, -1, -1, -1]
    q = np.zeros(n)  # the joints turning the mapped links nearest those turns, hinges bending as the human's
    for _ in range(100):  # Gauss-Newton, its Jacobian by finite differences
        Q = q + np.vstack([np.zeros(n), 1e-3 * np.eye(n)])
        P = robot.forward_kinematics_numpy(Q.astype(np.float32), np.tile(_IDENTITY_POSE, (n + 1, 1)), device="cpu")
        P = P.astype(np.float64)
        error = quaternion_raw_multiply(np.broadcast_to(inverse, P[:, mapped, 3:].shape), P[:, mapped, 3:])
        bend = np.cross(quaternion_apply(P[:, child, 3:], np.broadcast_to(axes, (n + 1, *axes.shape))), flex)
        r = [error[..., 1:] * np.sign(error[..., :1]), bend, 1e-2 * Q]
        r = np.concatenate([v.reshape(n + 1, -1) for v in r], 1)
        J = (r[1:] - r[0]).T / 1e-3
        step = lstsq_numpy(np.vstack([J, 0.1 * np.eye(n)]), np.concatenate([r[0], np.zeros(n)]))  # damped
        q = q - step * min(1.0, 0.1 / np.abs(step).max())  # small steps: the nearest pose, not a far one
    T = robot.forward_kinematics_numpy(q[None].astype(np.float32), _IDENTITY_POSE[None], device="cpu")[0]
    centre = {part: T[index[part], :3] + quaternion_apply(T[index[part], 3:], pivot[part]) for part in parts}
    lowest = min(centre[part][2] for part in parts)
    ends = [part for part in parts if centre[part][2] < lowest + 0.02]  # the lowest, and their chains' tops
    root = next(part for part in skeleton.joints if part in links)  # the skeleton's first (its root)
    spans = []
    for end in ends:  # each from its chain's top below the root
        top = end
        while up[top] not in (None, root):
            top = up[top]
        spans.append(np.linalg.norm(centre[top] - centre[end]))
    scale = float(np.mean(spans)) / (_HUMAN_SPAN * config.human_height_assumption)
    for part in parts:  # each link with one mapped child turned the rest of the way (past its joints) onto the bone
        below = [k for k in parts if up[k] == part]
        if len(below) == 1:
            a, b = centre[below[0]] - centre[part], np.subtract(rest[below[0]], rest[part])
            a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
            turn = np.concatenate([[1 + a @ b], np.cross(a, b)])
            T[index[part], 3:] = quaternion_raw_multiply(turn / np.linalg.norm(turn), T[index[part], 3:])
    mapping = {}
    for part, link in links.items():  # the link's T-pose frame from the joint's; its origin from its pivot
        q_wxyz_joint_world = np.array(skeleton.q_wxyz_world_joint[part], np.float32) * np.array([1, -1, -1, -1])
        offset = quaternion_raw_multiply(q_wxyz_joint_world, T[index[part], 3:]).astype(np.float32)
        mapping[link] = LinkMapping(skeleton.joints[part], -pivot[part].astype(np.float32), offset)
    terms = copy.deepcopy(config.terms)
    for owner in [*terms, *(value for term in terms for value in vars(term).values() if isinstance(value, Cost))]:
        for name, weight in list(vars(owner).items()):
            if name in ("weight", "position_weight", "orientation_weight") and isinstance(weight, Mapping):
                # parts become their links; other parts (not on this robot) go
                weight = {links.get(k, k): w for k, w in weight.items() if k in links or k not in skeleton.joints}
                setattr(owner, name, weight)
    changes: Dict[str, Any] = {
        "link_mapping": mapping,
        "scale_table": {skeleton.joints[part]: scale for part in links},
        "human_root_name": skeleton.joints[root],
        "terms": terms,
    }
    if isinstance(config, HumanoidRetargeterOfflineConfig):
        feet = [links[part] for part in ends] if config.foot_links is None else config.foot_links
        changes["foot_links"] = [links.get(name, name) for name in feet]
    return replace(config, **changes)


__all__ = [
    "CorrespondenceEdge",
    "HumanoidContext",
    "HumanoidRetargeterOfflineConfig",
    "HumanoidRetargeterOnlineConfig",
    "HumanoidTrajectoryConfig",
    "LinkMapping",
    "TargetArrays",
]
