from enum import Enum
from typing import TYPE_CHECKING, Any, Mapping, Optional, cast

from robokit.costs.cost import VarKey
from robokit.opt.optimizer import Context, Cost
from robokit.opt.var_values import VarValues
from robokit.robo.robot_state import RobotState


if TYPE_CHECKING:
    from robokit.robo.robot import Robot


class RobotCost(Cost):
    """Serial preparation shared by terms that consume a robot state."""

    robot: Optional["Robot"] = None
    var_key: Enum = VarKey.ROBOT
    precompute_collision_geometry: str = ""

    def resolve(self, var_values: VarValues, context: Mapping[Context, Any]):
        """Swap placeholders, then take the robot of the state this term reads."""
        super().resolve(var_values, context)
        self.set_robot(cast(RobotState, var_values.get(self.var_key)).robot)

    @property
    def version(self) -> int:
        """`Cost.version`, plus its robot's `sphere_revision` (fused args that hold its spheres take them anew)."""
        return super().version + (0 if self.robot is None else self.robot.spec.sphere_revision)

    def set_robot(self, robot: "Robot"):
        self.robot = robot

    def precompute(self, var_values: VarValues, need_gradient: bool = False):
        """Prepare kinematics and geometry required by the term."""
        robot = cast("Robot", self.robot)
        state = cast(RobotState, var_values.get(self.var_key))
        if not state.is_fk_computed:
            robot.forward_kinematics(state)
        if self.precompute_collision_geometry == "sphere" and not state.is_collision_spheres_computed:
            robot.transform_collision_spheres(state)
        if self.precompute_collision_geometry == "capsule" and not state.is_capsules_computed:
            robot.transform_collision_capsules(state)
        if need_gradient and not state.is_motion_subspace_computed:
            robot.compute_motion_subspace(state)
