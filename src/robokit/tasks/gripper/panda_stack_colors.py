"""Stack the specified colors with the Panda's relative Cartesian controller."""

from dataclasses import replace

from robokit.env import Termination
from robokit.tasks.gripper.panda_stack import PANDA_STACK_IK_REL, success


PANDA_STACK_RED_GREEN = replace(
    PANDA_STACK_IK_REL, terminations={**PANDA_STACK_IK_REL.terminations, "success": Termination(success, order=(1, 2))}
)
PANDA_STACK_RED_GREEN_BLUE = replace(
    PANDA_STACK_IK_REL,
    terminations={**PANDA_STACK_IK_REL.terminations, "success": Termination(success, order=(1, 2, 0))},
)
PANDA_STACK_BLUE_GREEN = replace(
    PANDA_STACK_IK_REL, terminations={**PANDA_STACK_IK_REL.terminations, "success": Termination(success, order=(0, 2))}
)
PANDA_STACK_BLUE_GREEN_RED = replace(
    PANDA_STACK_IK_REL,
    terminations={**PANDA_STACK_IK_REL.terminations, "success": Termination(success, order=(0, 2, 1))},
)
