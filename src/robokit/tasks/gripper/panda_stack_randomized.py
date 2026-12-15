"""Stack three independently selected cube instances with a Franka Panda."""

from dataclasses import replace

from robokit.env import Build, Observation, Termination, Use
from robokit.tasks.gripper.panda_stack import PANDA_STACK, PANDA_STACK_IK_REL, STACK, StackAction, build_scene, state


PANDA_STACK_RANDOMIZED = replace(
    PANDA_STACK,
    scene=Build(build_scene, randomize_cubes=True),
    observations={"policy": [Observation(state, pure=True)]},
    terminations={"timeout": Termination.after_steps(600)},
    components={**PANDA_STACK.components, "action": Use(StackAction, joint_reference=STACK.home_absolute[:7])},
    skip_empty_reset=True,
)

PANDA_STACK_RANDOMIZED_IK_REL = replace(
    PANDA_STACK_IK_REL,
    scene=Build(build_scene, pose="relative", randomize_cubes=True),
    observations=PANDA_STACK_RANDOMIZED.observations,
    terminations=PANDA_STACK_RANDOMIZED.terminations,
    skip_empty_reset=True,
)


__all__ = ["PANDA_STACK_RANDOMIZED", "PANDA_STACK_RANDOMIZED_IK_REL"]
