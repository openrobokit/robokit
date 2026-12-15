# Motion Planning

::: robokit.helpers.motion_plan.SegmentMotionPlanner
::: robokit.helpers.motion_plan.SequenceMotionPlanner
::: robokit.helpers.motion_plan.MotionPlannerConfig
::: robokit.helpers.motion_plan.MotionPlanResult
::: robokit.helpers.motion_plan.PlanState
::: robokit.helpers.motion_plan.AttachedObject
::: robokit.helpers.motion_plan.Segment

## Objective configuration

`GradientTrajectoryOptimizerConfig` and `MppiTrajectoryOptimizerConfig` accept
`terms`, a list of `ResidualCost` templates. Objective weights and cost options
are term constructor parameters. Use `config.term(name)` to retrieve a named term;
for `TrajectoryCost`, configure its `dense_term`. `deepcopy(config)` creates an independent preset
whose term attributes can be assigned directly. Config-level cost-weight arguments have
been removed. IK objectives are supplied through `MotionPlannerConfig.goal_ik`.
