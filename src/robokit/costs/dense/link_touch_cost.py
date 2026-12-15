"""`LinkTouchCost`: each link's closest collision sphere drawn onto a scene's surface."""

from typing import TYPE_CHECKING, Literal, Optional, Sequence, Union

import numpy as np
import warp as wp

from robokit.costs.dense.scene_collision_cost import SceneCollisionCost
from robokit.costs.robot_cost import RobotCost
from robokit.geom.scene import WarpScene
from robokit.opt.optimizer import Context, ResidualCost
from robokit.opt.var_values import VarValues


if TYPE_CHECKING:
    from robokit.robo.robot import Robot


@wp.kernel
def _closest_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    offsets: wp.array1d(dtype=wp.int32),
    spheres: wp.array1d(dtype=wp.int32),
    radii: wp.array1d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.int32),
):
    b, k = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    best = offsets[k]  # (every sphere off: its first, a row of none)
    low = float(1.0e30)
    for j in range(offsets[k], offsets[k + 1]):
        r = residuals[b, j]
        if r < low:
            if radii[spheres[j]] > -1.0e8:  # (an off sphere, radius -1e9: never the closest)
                best = j
                low = r
    out[b, k] = best


@wp.kernel
def _gather_residual_kernel(
    residuals: wp.array2d(dtype=wp.float32),
    closest: wp.array2d(dtype=wp.int32),
    row: int,
    out: wp.array2d(dtype=wp.float32),
):
    b, k = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    out[b, row + k] = residuals[b, closest[b, k]]


@wp.kernel
def _gather_jacobian_kernel(
    jacobian: wp.array3d(dtype=wp.float32),
    closest: wp.array2d(dtype=wp.int32),
    row: int,
    out: wp.array3d(dtype=wp.float32),
):
    b, k, d = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    out[b, row + k, d] = jacobian[b, closest[b, k], d]


class LinkTouchCost(RobotCost, ResidualCost):
    """Per link, `weight * min_i |sdf(c_i) - r_i|` over its spheres on, so only its closest sphere must touch.

    Example:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import trimesh
        >>> from robot_descriptions.loaders.yourdfpy import load_robot_description
        >>> from robokit.robo import Robot
        >>> from robokit.costs.cost import VarKey
        >>> path = Path(tempfile.mkdtemp()) / "spheres.yml"
        >>> _ = path.write_text("collision_spheres: {panda_hand: [{center: [0, 0, 0], radius: 0.02}]}")
        >>> panda = load_robot_description("panda_description")
        >>> robot = Robot.load(panda, load_collision_spheres=True, collision_spheres_path=path)
        >>> box = WarpScene(1, "cpu").add("mesh", [trimesh.creation.box((0.2, 0.2, 0.2))])
        >>> term = LinkTouchCost(robot, ["panda_hand"], box, weight=2.0)
        >>> q = wp.array(np.zeros((1, robot.num_actuated_joints), np.float32), dtype=wp.float32, device="cpu")
        >>> var = VarValues({VarKey.ROBOT: robot.state(q=q)})
        >>> term.precompute(var)
        >>> T = robot.forward_kinematics(robot.state(q=q)).T_world_link.numpy()[0, robot.link_names.index("panda_hand")]
        >>> gap = np.abs(
        ...     np.abs(T[:3]).max() - 0.1 - 0.02
        ... )  # the hand's sphere centre beyond the box's face, less its radius
        >>> bool(np.isclose(term.compute_weighted_residual(var).numpy()[0, 0], 2.0 * gap, atol=1e-4))
        True

    Args:
        robot: The robot; None for a helper's template.
        link_names: The links that touch, each with collision spheres.
        scene: The scene whose surface they touch.
        scene_indices: Each grasp group's scene, as `SceneCollisionCost`'s.
        weight: One weight, or one per link.
        residual_mode: `abs`, or `sqrt_abs` for `sqrt(|d| + residual_eps)`.
        residual_eps: `sqrt_abs`'s offset.
    """

    def __init__(
        self,
        robot: Optional["Robot"] = None,
        link_names: Sequence[str] = (),
        scene: Optional[Union[WarpScene, Context]] = None,
        scene_indices: Optional[Union[wp.array, Context]] = None,
        weight: Union[float, Sequence[float]] = 1.0,
        residual_mode: Literal["abs", "sqrt_abs"] = "abs",
        residual_eps: float = 1e-6,
        name: str = "",
    ):
        self.name, self.link_names, self.scene, self.scene_indices = name, list(link_names), scene, scene_indices
        self.weight, self.residual_eps = weight, residual_eps
        self.residual_mode: Literal["abs", "sqrt_abs"] = residual_mode
        self._residuals: Optional[wp.array] = None
        self._jacobian: Optional[wp.array] = None
        self._closest: Optional[wp.array] = None
        self._offsets: Optional[wp.array] = None
        self._spheres: Optional[wp.array] = None
        self.robot = None
        if robot is not None:
            self.set_robot(robot)

    def set_robot(self, robot: "Robot"):
        """Build the spheres' surface-distance term, its spheres grouped by link."""
        self.robot = robot
        spec = robot.spec
        spheres = [
            np.flatnonzero(spec.collision_spheres_link_indices == spec.link_names.index(n)) for n in self.link_names
        ]
        if any(len(s) == 0 for s in spheres):
            raise ValueError(f"every link of {self.link_names} needs collision spheres")
        counts = [len(s) for s in spheres]
        self._offsets_np = np.cumsum([0, *counts]).astype(np.int32)
        self._spheres_np = np.concatenate(spheres).astype(np.int32)
        weights = np.broadcast_to(np.asarray(self.weight, dtype=np.float32), (len(spheres),))
        self.spheres = SceneCollisionCost(
            robot=robot,
            scene=self.scene,
            scene_indices=self.scene_indices,
            weight=np.repeat(weights, counts).tolist(),
            sphere_indices=self._spheres_np.tolist(),
            residual_mode=self.residual_mode,
            residual_eps=self.residual_eps,
            penalty="surface_distance",
        )

    @property
    def residual_dim(self) -> int:
        return len(self.link_names)

    def precompute(self, var_values: VarValues, need_gradient: bool = False):
        self.spheres.precompute(var_values, need_gradient)

    def compute_weighted_residual(
        self, var_values: VarValues, out_residual: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        """Every sphere's residual, on the tape so autodiff reaches it, then each link's smallest among those on."""
        b, device = var_values.batch_size, var_values.device
        if self._residuals is None:
            self._residuals = wp.zeros(
                (b, self.spheres.residual_dim), dtype=wp.float32, device=device, requires_grad=True
            )
            self._closest = wp.zeros((b, self.residual_dim), dtype=wp.int32, device=device)
            self._offsets = wp.from_numpy(self._offsets_np, dtype=wp.int32, device=device)
            self._spheres = wp.from_numpy(self._spheres_np, dtype=wp.int32, device=device)
        self.spheres.compute_weighted_residual(var_values, out_residual=self._residuals, row_offset=0)
        radii = var_values.get(self.var_key).spec_tensors.collision_sphere_radii  # (live: -1e9 turns one off)
        wp.launch(
            _closest_kernel,
            dim=(b, self.residual_dim),
            inputs=[self._residuals, self._offsets, self._spheres, radii],
            outputs=[self._closest],
            device=device,
        )
        if out_residual is None:
            out_residual, row_offset = wp.zeros((b, self.residual_dim), dtype=wp.float32, device=device), 0
        wp.launch(
            _gather_residual_kernel,
            dim=(b, self.residual_dim),
            inputs=[self._residuals, self._closest, row_offset],
            outputs=[out_residual],
            device=device,
        )
        return out_residual

    def compute_weighted_jacobian_analytic(
        self, var_values: VarValues, out_jacobian: Optional[wp.array] = None, row_offset: int = 0
    ) -> wp.array:
        """Each link's closest sphere's row, from the scene query of the last `compute_weighted_residual`."""
        b, dofs, device = var_values.batch_size, var_values.tangent_dim, var_values.device
        if self._jacobian is None:
            self._jacobian = wp.zeros((b, self.spheres.residual_dim, dofs), dtype=wp.float32, device=device)
        if out_jacobian is None:
            out_jacobian, row_offset = wp.zeros((b, self.residual_dim, dofs), dtype=wp.float32, device=device), 0
        self.spheres.compute_weighted_jacobian_analytic(var_values, out_jacobian=self._jacobian, row_offset=0)
        wp.launch(
            _gather_jacobian_kernel,
            dim=(b, self.residual_dim, dofs),
            inputs=[self._jacobian, self._closest, row_offset],
            outputs=[out_jacobian],
            device=device,
        )
        return out_jacobian


__all__ = ["LinkTouchCost"]
