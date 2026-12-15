"""Grasp presets: annealed GD (DexGraspNet's) and LM on 4 contacts, and BODex's wrench QP; deep-copy one to tune it."""

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import numpy as np

from robokit.costs.cost import VarKey
from robokit.costs.dense.force_closure_cost import ForceClosureCost
from robokit.costs.dense.grasp_wrench_cost import GraspWrenchCost
from robokit.costs.dense.link_touch_cost import LinkTouchCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.scene_distance_cost import SceneDistanceCost
from robokit.costs.dense.self_collision_cost import SelfCollisionCost
from robokit.helpers.grasp.config import GraspContext, GraspOptimizerConfig, GraspRank, GraspStage
from robokit.helpers.grasp.grasp_var import ContactSamplerConfig
from robokit.opt.gd.optimizer import AnnealedGDConfig
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage


if TYPE_CHECKING:
    from robokit.robo import Robot
    from robokit.robo.robot_spec import CollisionGeom


ctx = GraspContext


def build_annealed_gd_config(num_contacts: int = 4) -> GraspOptimizerConfig:
    """Annealed GD on `num_contacts` contacts; weight `sqrt(2 w)` makes GD's `0.5 (weight r)²` the potential `w r²`."""
    distance = SceneDistanceCost(
        warp_meshes=ctx.TARGET,
        num_contact_points=num_contacts,
        points_var_key=VarKey.CONTACTS,
        weight=math.sqrt(200.0),
        residual_mode="sqrt_abs",
    )
    solver = AnnealedGDConfig(
        max_iter=6000, learning_rate=0.005, gradient_mode="autodiff", cuda_graph_mode="iter", early_stopping_interval=0
    )
    return (
        GraspOptimizerConfig(solver=solver)
        .add(distance, name="distance")
        .add(
            ForceClosureCost(
                warp_meshes=ctx.TARGET,
                num_contact_points=num_contacts,
                points_var_key=VarKey.CONTACTS,
                weight=math.sqrt(2.0),
                distance_term=distance,  # one contact query serves both terms
            ),
            name="force_closure",
        )
        .add(PositionLimit(weight=math.sqrt(2.0), residual_mode="sqrt_abs"), name="joint_limit")
        .add(
            SceneCollisionCost(
                scene=ctx.SCENE,
                scene_indices=ctx.SCENE_INDICES,
                weight=math.sqrt(200.0),
                margin=0.0,
                residual_mode="sqrt_abs",
            ),
            name="scene_collision",
        )
        .add(SelfCollisionCost(weight=math.sqrt(20.0), margin=0.01, residual_mode="sqrt_abs"), name="self_collision")
    )


def build_power_grasp_config(touch_links: Sequence[str]) -> GraspOptimizerConfig:
    """Power grasps: annealed GD on 5 contacts, 5000 iterations, no self-collision margin, `touch_links` on the target.

    Args:
        touch_links: The links pulled onto the target, the first (the palm) twice as hard.

    Example:
        >>> config = build_power_grasp_config(["palm", "thumb_tip", "index_middle"])
        >>> config.solver.max_iter, config.term("touch").weight[0] == 2 * math.sqrt(200.0)
        (5000, True)
    """
    config = build_annealed_gd_config(num_contacts=5)
    config.solver = replace(config.solver, max_iter=5000)
    self_collision = config.term("self_collision")
    self_collision.weight, self_collision.margin = math.sqrt(40.0), 0.0
    touch = [math.sqrt(200.0) * w for w in [2.0] + [1.0] * (len(touch_links) - 1)]
    return config.add(
        LinkTouchCost(
            link_names=list(touch_links),
            scene=ctx.TARGET,
            scene_indices=ctx.SCENE_INDICES,
            weight=touch,
            residual_mode="sqrt_abs",
        ),
        name="touch",
    )


def build_lm_config(num_contacts: int = 4) -> GraspOptimizerConfig:
    """LM on raw residuals; it cannot step a discrete choice, so a sampler redraws the contacts every 8 iterations."""
    distance = SceneDistanceCost(
        warp_meshes=ctx.TARGET, num_contact_points=num_contacts, points_var_key=VarKey.CONTACTS, weight=100.0
    )
    solver = PopulationSolverConfig(
        stages=[Stage(64, 1, LMOptimizerConfig(lm_lambda=1.0), sample_every=8)],
        samplers=[ContactSamplerConfig()],
        cuda_graph_mode="iter",
    )
    return (
        GraspOptimizerConfig(solver=solver, switch_probability=0.0, base_step_scale=1e-3)
        .add(distance, name="distance")
        .add(
            ForceClosureCost(
                warp_meshes=ctx.TARGET,
                num_contact_points=num_contacts,
                points_var_key=VarKey.CONTACTS,
                weight=1.0,
                distance_term=distance,
            ),
            name="force_closure",
        )
        .add(PositionLimit(weight=10.0), name="joint_limit")
        .add(
            SceneCollisionCost(scene=ctx.SCENE, scene_indices=ctx.SCENE_INDICES, weight=150.0, margin=0.005),
            name="scene_collision",
        )
        .add(SelfCollisionCost(weight=10.0, margin=0.01), name="self_collision")
    )


def build_wrench_qp_config(
    robot: "Robot",
    contact_spheres: Sequence[Tuple[str, int]],
    pressure_groups: Sequence[Tuple[Sequence[int], float]] = (),
    fingertips: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    hand_geoms: Optional[Sequence["CollisionGeom"]] = None,
    hand_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    seeds: int = 16,
    keep: int = 2,
    gap: float = 0.01,
) -> GraspOptimizerConfig:
    """The wrench energy by LM: pre-grasp and grasp on `TARGET`, then the best `keep` seeds touch `FINE`.

    Args:
        robot: The floating hand whose collision spheres include the contacts.
        contact_spheres: Each contact's `(link, k)`: the k-th collision sphere of that link.
        pressure_groups: (contacts, minimum summed pressure) pairs, e.g. all contacts >= 1, the thumb >= 0.5.
        fingertips: The touch's contacts: candidate centers `(m, K, 3)` in the contacts' link frames, and radii `(m,)`.
        hand_geoms: The hand's exact shapes, which the touch and the ranking keep apart; None: the spec's geoms.
        hand_pairs: The `hand_geoms` index pairs that may collide; None: the non-adjacent ones.
        seeds: Seeds per grasp in the coarse stages.
        keep: Each grasp's best seeds that touch.
        gap: The pre-grasp's contact offset and the squeeze depth (m); torques need `GraspOptimizer.set_objects`.

    Example:
        >>> from robokit.assets.robots.end_effectors import allegro_hand
        >>> from robokit.robo import Robot
        >>> robot = Robot.load(
        ...     str(allegro_hand.URDF_PATH_RIGHT),
        ...     load_collision_spheres=True,
        ...     collision_spheres_path=allegro_hand.COLLISION_SPHERE_PATH_RIGHT,
        ... )
        >>> tips = [("link_3.0_tip", 0), ("link_7.0_tip", 0), ("link_11.0_tip", 0), ("link_15.0_tip", 0)]
        >>> config = build_wrench_qp_config(robot, tips, pressure_groups=[([0, 1, 2, 3], 1.0), ([3], 0.5)])
        >>> [stage.solver.stages[0].num_candidates for stage in config.stages], config.squeeze
        ([16, 2], 0.01)
    """
    spec = robot.spec
    links = spec.collision_spheres_link_indices
    tip_spheres = [np.flatnonzero(links == spec.link_names.index(link))[int(k)] for link, k in contact_spheres]
    others = np.setdiff1d(np.arange(len(links)), tip_spheres).tolist()  # the spheres that stay off the object
    spheres = {
        "num_contact_points": len(tip_spheres),
        "local_contact_points": spec.local_collision_sphere_centers[tip_spheres],
        "contact_link_indices": links[tip_spheres],
        "contact_radii": spec.local_collision_sphere_radii[tip_spheres],
        "pressure_groups": pressure_groups,
    }
    tips = (
        spheres
        if fingertips is None
        else {**spheres, "contact_candidates": fingertips[0], "contact_radii": fingertips[1]}
    )

    def collisions(scene: GraspContext, margin: float, self_margin: float, weight: float, exact: bool) -> list:
        """The non-contact spheres off the object, and the hand off itself (exact: on `hand_geoms`)."""
        return [
            SceneCollisionCost(
                scene=scene,
                scene_indices=ctx.SCENE_INDICES,
                weight=weight,
                margin=margin,
                residual_mode="abs",
                sphere_indices=others,
            ),
            SelfCollisionCost(
                representation="geom" if exact else "sphere",
                weight=weight,
                margin=self_margin,
                residual_mode="abs",
                geoms=hand_geoms if exact else None,
                pairs=hand_pairs if exact else None,
            ),
        ]

    def stage(wrench: GraspWrenchCost, iters: int, width: int, exact: bool) -> Tuple[list, PopulationSolverConfig]:
        """LM on `wrench`, the joint limits and the collisions, over `width` seeds per grasp."""
        lm = LMOptimizerConfig(lm_lambda=1.0, cuda_graph_mode="iter", early_stopping_interval=0)
        solver = PopulationSolverConfig(
            stages=[Stage(iters, width, lm)], cuda_graph_mode="iter", use_early_stopping=False
        )
        terms = [wrench, PositionLimit(weight=10.0, residual_mode="abs")]
        return terms + collisions(ctx.FINE if exact else ctx.SCENE, 0.005, 0.002, 150.0, exact), solver

    pre_terms, pre_solver = stage(GraspWrenchCost(**spheres, warp_meshes=ctx.TARGET, gap=gap), 48, seeds, False)
    grasp = stage(GraspWrenchCost(**spheres, warp_meshes=ctx.TARGET, energy="track"), 16, seeds, False)
    touch = stage(GraspWrenchCost(**tips, warp_meshes=ctx.FINE, energy="touch"), 16, keep, True)
    rank = GraspRank(
        GraspWrenchCost(**tips, warp_meshes=ctx.FINE, admm_iters=200), collisions(ctx.FINE, 0.0, 0.0, 1.0, True)
    )
    return GraspOptimizerConfig(
        terms=pre_terms,
        solver=pre_solver,
        switch_probability=0.0,
        base_step_scale=1e-3,
        stages=[GraspStage(*grasp), GraspStage(*touch, keep=keep, hold_wrist=True)],
        rank=rank,
        squeeze=gap,
    )


annealed_gd = build_annealed_gd_config()
lm = build_lm_config()


__all__ = [
    "annealed_gd",
    "build_annealed_gd_config",
    "build_lm_config",
    "build_power_grasp_config",
    "build_wrench_qp_config",
    "lm",
]
