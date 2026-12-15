"""Robot-free IK preset configs build with `IKSolver(presets.basic, robot, target_links)`."""

from robokit.costs.cost import VarKey
from robokit.costs.dense.configuration_cost import ConfigurationCost
from robokit.costs.dense.manipulability_cost import ManipulabilityCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.position_limit import PositionLimit
from robokit.costs.dense.rotation_cost import RotationCost
from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.dense.smoothness_cost import SmoothnessCost
from robokit.helpers.ik.config import IKContext, IKSolverConfig
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolverConfig, Stage
from robokit.opt.sampler import RobertsSamplerConfig


basic = (
    IKSolverConfig(sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0))
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
)

smooth = (
    IKSolverConfig(sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0))
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
    .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.1))
)

single_candidate = (
    IKSolverConfig(
        solver=PopulationSolverConfig(stages=[Stage(30, 1, LMOptimizerConfig(lm_lambda=1.0))], cuda_graph_mode="full"),
    )
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
    .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.1))
)

# basic's solve, ranked by cost plus the move from prev_state: as exact as basic (smooth biases it), and nearest
near = (
    IKSolverConfig(sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0))
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
    .add_score(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add_score(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add_score(PositionLimit(weight=50.0))
    .add_score(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.01))
)

# basic, clear of the scene `IKSolver(..., scene=scene)` takes, by a 5 mm margin: wider ones lose nearby targets
collision = (
    IKSolverConfig(sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0))
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
    .add(SceneCollisionCost(scene=IKContext.SCENE, weight=100.0, margin=0.005))
)

# basic, away from singular poses: one target link
manipulability = (
    IKSolverConfig(sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0))
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
    .add(ManipulabilityCost(frame_index=IKContext.TARGET_LINK, weight=0.01))
)

# positions alone (fingertips, points), one candidate
position = (
    IKSolverConfig(solver=single_candidate.solver)
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.0))
    .add(PositionLimit(weight=50.0))
    .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.1))
)

# several links' positions alone, such as a hand's links that place its arm on a grasp
link_positions = (
    IKSolverConfig()
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=20.0))
    .add(PositionLimit(weight=50.0))
)

# orientation alone: add the term that places the link, such as a `PixelCost`
rotation = (
    IKSolverConfig(sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(PositionLimit(weight=50.0))
    .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=1.0))
)

# an arm on a planar base (x, y, yaw); to track, add a `SmoothnessCost` whose `base_weight` damps the base
planar_base = (
    IKSolverConfig(
        optimize_base=True,
        base_init_sample_range=(1.0, 1.0, 0.0),
        base_active_mask=[1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0),
    )
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=10.0))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=5.0))
    .add(PositionLimit(weight=50.0, residual_mode="sqrt_abs"))  # steep at a limit: the joints stay within it
)

# a floating-base humanoid's hands: add its planted feet (fixed targets) and its balance (a `ComPositionCost`)
humanoid = (
    IKSolverConfig(
        optimize_base=True,
        solver=PopulationSolverConfig(
            stages=[
                Stage(10, 64, LMOptimizerConfig(lm_lambda=10.0)),
                Stage(16, 4, LMOptimizerConfig(lm_lambda=1.0)),
                Stage(0, 1),
            ],
            cuda_graph_mode="full",
        ),
        sampler=RobertsSamplerConfig(var_key=VarKey.ROBOT, keep_first=True, scale=1.0),
    )
    .add(PositionCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=1.5))
    .add(RotationCost(frame_index=IKContext.TARGET_LINKS, T_world_target=IKContext.TARGET, weight=0.3))
    .add(PositionLimit(weight=50.0))
    # base_weight locks base roll and pitch, and frees xyz and yaw (so the pelvis can shift to balance)
    .add(
        ConfigurationCost(
            rest_q=IKContext.REST_Q,
            T_world_base_rest=IKContext.REST_BASE,
            weight=0.05,
            base_weight=[0.0, 0.0, 0.0, 100.0, 100.0, 0.0],
        )
    )
    .add(SmoothnessCost(prev_var=IKContext.PREVIOUS_STATE, weight=0.03, base_weight=0.0))
)


__all__ = [
    "basic",
    "collision",
    "humanoid",
    "link_positions",
    "manipulability",
    "near",
    "planar_base",
    "position",
    "rotation",
    "single_candidate",
    "smooth",
]
