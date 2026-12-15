"""Masked trajectory contact between selected robot spheres and a scene surface."""

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np
import warp as wp

from robokit.costs.sparse.trajectory_collision_cost import TrajectoryCollisionCost
from robokit.opt.optimizer import Context


if TYPE_CHECKING:
    from robokit.geom import WarpScene
    from robokit.opt.var_values import VarValues
    from robokit.robo import Robot


class TrajectorySurfaceContactCost(TrajectoryCollisionCost):
    """Pull selected spheres to the surface of a static or per-frame scene, one residual per frame and sphere."""

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        scene: Optional[Union["WarpScene", Context]] = None,
        num_frames: Optional[int] = None,
        sphere_indices: Optional[Union[Sequence[int], np.ndarray, Context]] = None,
        weight: Union[float, Sequence[float]] = 100.0,
        contact_mask: Optional[Union[np.ndarray, wp.array, Context]] = None,
        scene_indices: Optional[Union[wp.array, Context]] = None,
        active_actuated_indices: Optional[Union[Sequence[int], np.ndarray]] = None,
        name: str = "",
    ) -> None:
        super().__init__(
            robot=robot,
            scene=scene,
            num_frames=num_frames,
            weight=weight,
            margin=0.0,
            sphere_indices=sphere_indices,
            scene_indices=scene_indices,
            active_actuated_indices=active_actuated_indices,
            penalty="surface_distance",
            name=name,
            frame_sphere_mask=contact_mask,
        )

    def resolve(self, var_values: "VarValues", context: Mapping[Context, Any]):
        """Build like a collision term; a weighted surface contact needs a scene."""
        super().resolve(var_values, context)
        if np.any(self.weight) and self._scene is None:
            raise ValueError("surface contacts require a scene.")

    def set_contact_mask(self, contact_mask: wp.array) -> None:
        """Set active contacts shaped `(batch, frames, selected spheres)`."""
        self.set_frame_sphere_mask(contact_mask)


__all__ = ["TrajectorySurfaceContactCost"]
