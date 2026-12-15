"""Shared data and helpers for built-in hand presets."""

from copy import deepcopy
from dataclasses import fields, replace
from types import ModuleType
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from robokit.assets.datasets.spider import PALM_AXES
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.frame_vector_cost import FrameVectorCost
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.costs.sparse.trajectory_position_cost import TrajectoryContactCost, TrajectoryPositionCost
from robokit.costs.sparse.trajectory_surface_contact_cost import TrajectorySurfaceContactCost
from robokit.costs.trajectory_cost import TrajectoryCost
from robokit.helpers.hand_retargeting.config import (
    HandContext,
    HandRetargeterOfflineConfig,
    HandRetargeterOnlineConfig,
    HandSpec,
    HandTrajectoryConfig,
)
from robokit.opt.optimizer import ResidualCost
from robokit.opt.population_solver import PopulationSolverConfig
from robokit.utils.ee_coord_utils import MANO_RIGHT_HAND_COORD_SPEC


TARGET_COORD_SPEC = MANO_RIGHT_HAND_COORD_SPEC
TARGET_NAMES = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
)
TARGET_CHAINS = (
    ("thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"),
    ("index_mcp", "index_pip", "index_dip", "index_tip"),
    ("middle_mcp", "middle_pip", "middle_dip", "middle_tip"),
    ("ring_mcp", "ring_pip", "ring_dip", "ring_tip"),
    ("pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"),
)
FIVE_FINGERTIPS = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")
FOUR_FINGERTIPS = ("thumb_tip", "index_tip", "middle_tip", "ring_tip")
THREE_FINGERTIPS = ("thumb_tip", "index_tip", "middle_tip")

FIVE_ROOT_TIP_PAIRS = tuple(("wrist", tip) for tip in FIVE_FINGERTIPS)
FOUR_ROOT_TIP_PAIRS = tuple(("wrist", tip) for tip in FOUR_FINGERTIPS)
THREE_ROOT_TIP_PAIRS = tuple(("wrist", tip) for tip in THREE_FINGERTIPS)
FIVE_TIP_PAIRS = tuple((origin, task) for i, origin in enumerate(FIVE_FINGERTIPS) for task in FIVE_FINGERTIPS[i + 1 :])
FOUR_TIP_PAIRS = tuple((origin, task) for i, origin in enumerate(FOUR_FINGERTIPS) for task in FOUR_FINGERTIPS[i + 1 :])
THREE_PINCH_PAIRS = (("thumb_tip", "index_tip"), ("thumb_tip", "middle_tip"))
FOUR_PINCH_PAIRS = tuple(("thumb_tip", tip) for tip in FOUR_FINGERTIPS[1:])
FIVE_PINCH_PAIRS = tuple(("thumb_tip", tip) for tip in FIVE_FINGERTIPS[1:])
FOUR_DIRECTION_PAIRS = tuple((chain[i], chain[i + 1]) for chain in TARGET_CHAINS[:4] for i in range(len(chain) - 1))
FIVE_ROOT_JOINT_PAIRS = (
    ("wrist", "thumb_mcp"),
    ("wrist", "index_pip"),
    ("wrist", "middle_pip"),
    ("wrist", "ring_pip"),
    ("wrist", "pinky_pip"),
)
XARM7_INIT_Q: Dict[str, float] = dict(
    zip(
        ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"),
        np.deg2rad((-1.8, 7.7, 1.8, 13.7, 180.0, 83.9, -0.2)).tolist(),
    )
)


def correspondences(
    target_link_names: Mapping[str, str], target_pairs: Sequence[Tuple[str, str]], weight: float = 1.0
) -> Dict[Tuple[str, str, str, str], float]:
    """Build weighted correspondences from semantic target pairs."""
    return {(target_link_names[origin], target_link_names[task], origin, task): weight for origin, task in target_pairs}


def offline_config(
    spec: HandSpec,
    online: HandRetargeterOnlineConfig,
    *,
    wrist_weight: float = 10.0,
    fingertip_weight: float = 8.0,
    rotation_weight: float = 0.05,
    sigma: float = 2.5,
    solver: Optional[PopulationSolverConfig] = None,  # replaces online's per-frame solve
    start_iters: int = 0,
) -> HandRetargeterOfflineConfig:
    """Build offline settings: online's objective (its self-collision: load the spheres), the wrist and tips, smoothed.

    Example:
        >>> from robokit.helpers.hand_retargeting.presets import shadow
        >>> config = offline_config(shadow.spec, shadow.online)
        >>> config.reference_origin, config.output_ema_alpha, [term.name for term in config.terms][-3:]
        ('wrist', 1.0, ['wrist', 'fingertips', 'root_rotation'])
    """
    ctx = HandContext
    terms = [
        *[deepcopy(term) for term in online.terms],
        FrameVectorCost(
            targets=ctx.POINTS,
            target_names=ctx.TARGET_NAMES,
            target_links=ctx.TARGET_LINK_NAMES,
            weight={spec.root_target_name: wrist_weight},
            name="wrist",
        ),
        FrameVectorCost(  # the fingertips where the vectors put them; at target_scale 1, on the human's
            targets=ctx.SCALED_POINTS,
            target_names=ctx.TARGET_NAMES,
            target_links=ctx.TARGET_LINK_NAMES,
            weight=dict.fromkeys(spec.contact_target_names, fingertip_weight),
            weight_mode="normalized",
            huber_delta=1.0,
            name="fingertips",
        ),
        RotationCost(
            frame_index=ctx.ROOT_LINK, T_world_target=ctx.ROOT_POSE, weight=rotation_weight, name="root_rotation"
        ),
    ]
    settings = {field.name: deepcopy(getattr(online, field.name)) for field in fields(online)}
    settings.update(terms=terms, reference_origin="wrist", output_ema_alpha=1.0, solver=solver or settings["solver"])
    # an arm steps each clip in one window: a fresh window could settle on another IK branch, and blend across it
    window = HandRetargeterOfflineConfig.window if spec.floating_base else 1 << 30
    return HandRetargeterOfflineConfig(**settings, sigma=sigma, window=window, start_iters=start_iters)


def kinematics_config(offline: HandRetargeterOfflineConfig) -> HandRetargeterOfflineConfig:
    """Build `offline` without its self-collision, its palm held to the human's: the fastest, its fingers free to cross.

    Example:
        >>> from robokit.helpers.hand_retargeting.presets import allegro
        >>> [term.name for term in kinematics_config(allegro.offline).terms if "collision" in term.name]
        []
    """
    config = replace(offline, terms=[deepcopy(term) for term in offline.terms if term.name != "self_collision"])
    config.term("root_rotation").weight = 2.0  # the palm faces as the human's, as in `object_collision_config`
    return config


def object_collision_config(offline: HandRetargeterOfflineConfig) -> HandRetargeterOfflineConfig:
    """Build `offline` around an object: the human's fingertips lead, the palm follows, the hand out of `scene`.

    Example:
        >>> from robokit.helpers.hand_retargeting.presets import xhand
        >>> config = object_collision_config(xhand.offline)
        >>> config.term("collision").weight, config.target_scale, config.reference_origin
        (50.0, 1.0, 'world')
    """
    ctx = HandContext
    config = replace(offline, terms=deepcopy(offline.terms), target_scale=1.0, pinch_correspondences=())
    tips = config.term("fingertips")
    tips.weight = dict.fromkeys(tips.weight, 100.0)
    wrist = config.term("wrist")
    wrist.weight = dict.fromkeys(wrist.weight, 0.1)
    config.term("root_rotation").weight = 2.0
    config.term("smoothness").weight = 2.0
    collision = SceneCollisionCost(
        scene=ctx.SCENE,
        sphere_indices=ctx.COLLISION_SPHERES,
        scene_indices=ctx.SCENE_INDICES,
        weight=50.0,
        margin=0.005,
        name="collision",
    )
    solver = config.solver  # each frame from the last alone: a population's best start jumps between frames
    if isinstance(solver, PopulationSolverConfig):
        solver = replace(solver, stages=[replace(stage, num_candidates=1) for stage in solver.stages])
    return replace(config, terms=[*config.terms, collision], sigma=2.0, reference_origin="world", solver=solver)


def _contact_tasks() -> List[ResidualCost]:
    ctx = HandContext
    return [
        TrajectoryContactCost(
            contact_points=ctx.CONTACT_POINTS,
            contact_link_indices=ctx.CONTACT_LINKS,
            contact_mask=ctx.CONTACT_MASK,
            local_contact_points=ctx.LOCAL_CONTACT_POINTS,
            weight=100.0,
            contact_margin=0.01,
            name="contact",
        ),
        TrajectorySurfaceContactCost(
            scene=ctx.SCENE,
            sphere_indices=ctx.CONTACT_SPHERES,
            contact_mask=ctx.SURFACE_CONTACT_MASK,
            scene_indices=ctx.SCENE_INDICES,
            weight=0.0,
            name="surface_contact",
        ),
        TrajectoryCollisionCost(
            scene=ctx.SCENE,
            sphere_indices=ctx.COLLISION_SPHERES,
            scene_indices=ctx.SCENE_INDICES,
            frame_sphere_mask=ctx.VALID_FRAMES,
            weight=20.0,
            margin=0.005,
            name="collision",
        ),
    ]


def contact_config(config: HandTrajectoryConfig) -> HandTrajectoryConfig:
    """Derive contact tracking from a tracking config: pairwise shape, every mapped point, regularizers, contacts.

    >>> [term.name for term in contact_config(HandTrajectoryConfig()).terms][:3]
    ['retargeting', 'positions', 'velocity']
    """
    ctx, terms = HandContext, {term.name: deepcopy(term) for term in config.terms}
    positions = TrajectoryPositionCost(
        frame_index=ctx.TARGET_LINKS,
        target_positions=ctx.POINTS,
        target_point_indices=ctx.TARGET_POINTS,
        weight=terms["positions"].weight,
        name="positions",
    )
    kept = [terms[name] for name in ("velocity", "acceleration", "root_smoothness", "position_limit", "rest")]
    return replace(config, terms=[terms["retargeting"], positions, *kept, *_contact_tasks()])


def refine_config(config: HandTrajectoryConfig) -> HandTrajectoryConfig:
    """Derive anchored refinement from a tracking config: contacts near the init trajectory, its smoothness and limits.

    >>> [term.name for term in refine_config(HandTrajectoryConfig()).terms][:2]
    ['contact', 'anchor']
    """
    ctx, terms = HandContext, {term.name: deepcopy(term) for term in config.terms}
    contact, surface_contact, collision = _contact_tasks()
    anchor = TrajectoryCost(ConfigurationCost(rest_q=ctx.ANCHOR_Q, weight=1.0), name="anchor")
    base_anchor = TrajectoryCost(
        ConfigurationCost(T_world_base_rest=ctx.ANCHOR_BASE, weight=0.0, base_weight=20.0, include_joints=False),
        name="base_anchor",
    )
    kept = [terms[name] for name in ("velocity", "acceleration", "root_smoothness", "position_limit")]
    return replace(config, terms=[contact, anchor, surface_contact, collision, *kept, base_anchor])


def site_presets(
    base: ModuleType,
) -> Tuple[HandSpec, HandRetargeterOfflineConfig, HandRetargeterOfflineConfig, HandRetargeterOfflineConfig]:
    """`base`'s hand as an MJCF names its sites: the wrist on `right_palm`, each tip on `right_<tip>`; their configs.

    Returns:
        spec: Its `HandSpec`.
        kinematics, object_collision: `base`'s `offline_kinematics` and `offline_object_collision` on its sites.
        physics: That `offline_object_collision`, the palm held to the human's wrist, its targets smoothed 4 frames.

    Example:
        >>> from robokit.helpers.hand_retargeting.presets import xhand
        >>> spec, kinematics, object_collision, physics = site_presets(xhand)
        >>> spec.target_link_names["wrist"], physics.wrist_sigma
        ('right_palm', 4.0)
    """
    names = (base.spec.root_target_name, *base.spec.contact_target_names)
    links = {name: "right_palm" if name == names[0] else f"right_{name}" for name in names}
    spec = replace(
        base.spec,
        target_names=names,
        target_link_names=links,
        target_chains=tuple((names[0], name) for name in names[1:]),
        root_link_coord_spec=PALM_AXES,
        target_coord_spec=MANO_RIGHT_HAND_COORD_SPEC,
    )
    configs = []
    for offline in (base.offline_kinematics, base.offline_object_collision):
        pinches = tuple((links[a], links[b], a, b) for _, _, a, b in offline.pinch_correspondences)  # the sites' too
        config = replace(offline, terms=deepcopy(offline.terms), pinch_correspondences=pinches)
        vectors = config.term("vectors")  # each correspondence between the two targets' sites
        vectors.weight = {(links[a], links[b], a, b): weight for (_, _, a, b), weight in vectors.weight.items()}
        configs.append(config)
    physics = replace(configs[1], terms=deepcopy(configs[1].terms), wrist_sigma=4.0)
    physics.term("root_rotation").weight = 50.0
    wrist = physics.term("wrist")
    wrist.weight = dict.fromkeys(wrist.weight, 10.0)
    return spec, configs[0], configs[1], physics
