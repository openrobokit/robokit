"""Add elastic rods and cross-solver contacts to a Newton scene."""

from typing import Any, Callable, Dict, Mapping, Sequence, Tuple

import newton  # pyright: ignore[reportMissingImports]
import numpy as np
import torch
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD  # pyright: ignore[reportMissingImports]
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM  # pyright: ignore[reportMissingImports]

from robokit.sim.deformables import Rods


def build_rods(builder: newton.ModelBuilder, descriptor: Rods) -> Dict[str, Tuple[int, ...]]:
    """Append rods in descriptor order and index their segment bodies in the template world."""
    if not descriptor.rods or descriptor.vbd_iterations < 1 or descriptor.coupling_iterations < 1:
        raise ValueError("Rods require at least one cable and positive solver iteration counts")
    SolverVBD.register_custom_attributes(builder)
    result = {}
    for name, rod in descriptor.rods.items():
        points = np.asarray(rod.points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 3 or not np.isfinite(points).all():
            raise ValueError(f"{name}: a rod requires at least three finite 3D points")
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(lengths <= 0) or not np.isfinite(rod.radius) or not np.isfinite(rod.density):
            raise ValueError(f"{name}: rod lengths, radius and density must be finite and positive")
        if rod.radius <= 0 or rod.density <= 0:
            raise ValueError(f"{name}: rod radius and density must be positive")
        if not np.isfinite(rod.inertia_regularization) or rod.inertia_regularization < 0:
            raise ValueError(f"{name}: rod inertia regularization must be finite and nonnegative")
        material = newton.ModelBuilder.ShapeConfig(density=rod.density, mu=rod.friction, ke=1.0e6, kd=0.0, gap=0.002)
        bodies, joints = builder.add_rod(
            rod=newton.Rod(points, radius=rod.radius),
            cfg=material,
            label=name,
            stretch_stiffness=rod.stretch_stiffness,
            stretch_damping=rod.stretch_damping,
            bend_stiffness=rod.bend_stiffness,
            bend_damping=rod.bend_damping,
        )
        if rod.inertia_regularization:
            isotropic = np.eye(3) * rod.inertia_regularization
            for body in bodies:
                inertia = np.asarray(builder.body_inertia[body]).reshape(3, 3) + isotropic
                builder.body_inertia[body] = wp.mat33(inertia)  # pyright: ignore[reportCallIssue,reportArgumentType]
                builder.body_inv_inertia[body] = wp.mat33(np.linalg.inv(inertia))  # pyright: ignore[reportCallIssue,reportArgumentType]
        if rod.anchor_first:
            anchor = bodies[0]
            builder.body_mass[anchor] = builder.body_inv_mass[anchor] = 0.0
            builder.body_inertia[anchor] = builder.body_inv_inertia[anchor] = wp.mat33()
        for joint, distance in zip(joints, np.cumsum(lengths[::-1])[-2::-1]):
            if rod.tip_length > distance:
                weight = 1 - distance / rod.tip_length
                start = builder.joint_qd_start[joint] + 3
                builder.joint_target_ke[start : start + 3] = [
                    rod.bend_stiffness + weight * (rod.tip_stiffness - rod.bend_stiffness)
                ] * 3
        result[name] = tuple(bodies)
    return result


def build_solver(
    model: newton.Model,
    rigid_bodies: Sequence[int],
    rigid_joints: Sequence[int],
    rod_bodies: Sequence[int],
    rod_joints: Sequence[int],
    rigid_factory: Callable[[Any], SolverMuJoCo],
    descriptor: Rods,
) -> Tuple[SolverCoupledADMM, SolverMuJoCo, newton.CollisionPipeline]:
    """Partition rigid and cable bodies while coupling their collision response in both directions."""
    coupled = SolverCoupledADMM(
        model=model,
        entries=[
            SolverCoupled.Entry("rigid", rigid_factory, bodies=rigid_bodies, joints=rigid_joints),
            SolverCoupled.Entry(
                "rods",
                lambda view: SolverVBD(
                    view, iterations=descriptor.vbd_iterations, rigid_compliant_alm=True, rigid_contact_history=False
                ),
                bodies=rod_bodies,
                joints=rod_joints,
            ),
        ],
        coupling=SolverCoupledADMM.Config(
            iterations=descriptor.coupling_iterations,
            rho=500.0,
            baumgarte=0.5,
            contact_pairs=[SolverCoupledADMM.ContactPair(source="rigid", destination="rods")],
        ),
    )
    rigid = coupled.solver("rigid")
    assert isinstance(rigid, SolverMuJoCo)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=max(1024, model.world_count * 1024))
    return coupled, rigid, pipeline


@wp.kernel
def _min_distances(
    transforms: wp.array(dtype=wp.transform),
    body_of: wp.array(dtype=wp.int32),
    world_of: wp.array(dtype=wp.int32),
    groups: wp.array2d(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    shapes_a: wp.array(dtype=wp.int32),
    shapes_b: wp.array(dtype=wp.int32),
    points_a: wp.array(dtype=wp.vec3),
    points_b: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    margins_a: wp.array(dtype=wp.float32),
    margins_b: wp.array(dtype=wp.float32),
    distances: wp.array2d(dtype=wp.float32),
):
    contact = wp.tid()
    if contact >= count[0]:
        return
    a, b = shapes_a[contact], shapes_b[contact]
    if a < 0 or b < 0 or world_of[a] != world_of[b]:
        return
    body_a, body_b = body_of[a], body_of[b]
    if body_a < 0 or body_b < 0:
        return
    for pair in range(groups.shape[1]):
        if (groups[a, pair] | groups[b, pair]) == 3:
            delta = wp.sub(
                wp.transform_point(transforms[body_b], points_b[contact]),
                wp.transform_point(transforms[body_a], points_a[contact]),
            )
            gap = wp.dot(delta, normals[contact]) - margins_a[contact] - margins_b[contact]
            wp.atomic_min(distances, world_of[a], pair, gap)


class RodContacts:
    """Closest signed surface distance for each requested rigid body and rod segment group."""

    def __init__(self, rods: "RodState", pairs: Sequence[Tuple[str, str, slice]], cutoff: float):
        self.frames, self.model, self.contacts = rods.contact_frames, rods.model, rods.contacts
        self.cutoff = cutoff
        body_of = self.model.shape_body.numpy()
        shape_world = self.model.shape_world.numpy()
        groups = np.zeros((self.model.shape_count, len(pairs)), dtype=np.int32)
        links = rods.local_body_count
        for slot, (rigid_name, name, segments) in enumerate(pairs):
            local = rods.rigid_body_map[rigid_name]
            if local < 0:
                raise ValueError("Rod contact pairs require a rigid body that exists in every world")
            eligible = body_of - links * shape_world
            groups[(shape_world >= 0) & (eligible == local), slot] = 1
            groups[(shape_world >= 0) & np.isin(eligible, rods.local_rods[name][segments]), slot] = 2
        self.groups = wp.array(groups, dtype=wp.int32, device=self.model.device)
        self.distance = torch.full((rods.nworld, len(pairs)), cutoff, device=wp.device_to_torch(self.model.device))
        self._out = wp.from_torch(self.distance, dtype=wp.float32)

    def read(self) -> torch.Tensor:
        """Reduce active collision witnesses and clip the signed distances to the sensor range."""
        self.distance.fill_(self.cutoff)
        c, m = self.contacts, self.model
        wp.launch(
            _min_distances,
            dim=len(c.rigid_contact_shape0),
            inputs=[
                self.frames, m.shape_body, m.shape_world, self.groups, c.rigid_contact_count,
                c.rigid_contact_shape0, c.rigid_contact_shape1, c.rigid_contact_point0, c.rigid_contact_point1,
                c.rigid_contact_normal, c.rigid_contact_margin0, c.rigid_contact_margin1,
            ],
            outputs=[self._out],
            device=m.device,
        )  # fmt: skip
        return self.distance.clamp_(-self.cutoff, self.cutoff)


class RodState:
    """Batched segment state owned by Newton, with reset and rigid contact sensors for tasks."""

    def __init__(
        self,
        model: newton.Model,
        state: newton.State,
        contacts: newton.Contacts,
        nworld: int,
        local_rods: Mapping[str, Tuple[int, ...]],
        rigid_body_map: Mapping[str, int],
        descriptor: Rods,
    ):
        if model.body_count % nworld or set(local_rods) != set(descriptor.rods):
            raise ValueError("Every mixed world must contain the same named rod and body layout")
        self.model, self.contacts, self.nworld = model, contacts, nworld
        self.local_body_count = model.body_count // nworld
        self.local_rods, self.rigid_body_map = local_rods, rigid_body_map
        assert state.body_q is not None
        assert state.body_qd is not None
        self._body_q = state.body_q
        self.contact_frames = wp.clone(state.body_q)
        self._T = wp.to_torch(state.body_q).reshape(nworld, self.local_body_count, 7)
        self._v = wp.to_torch(state.body_qd).reshape(nworld, self.local_body_count, 6)
        self._slices = {name: slice(ids[0], ids[-1] + 1) for name, ids in local_rods.items()}
        self._all = slice(min(section.start for section in self._slices.values()), self.local_body_count)
        self._initial = self._T[:, self._all].clone()

    def capture_contact_frames(self):
        """Keep the body transforms used to generate the current collision witnesses."""
        wp.copy(self.contact_frames, self._body_q)

    def reset(self, mask: wp.array):
        """Restore the selected worlds' rod centers and quaternions, with zero segment velocity."""
        selected = wp.to_torch(mask)[: self.nworld].bool()[:, None, None]
        bodies, velocity = self._T[:, self._all], self._v[:, self._all]
        bodies.copy_(torch.where(selected, self._initial, bodies))
        velocity.masked_fill_(selected, 0.0)

    def translate(self, mask: torch.Tensor, offsets: torch.Tensor):
        """Translate the selected rods with their fixture during an episode reset."""
        self._T[:, self._all, :3].add_(torch.where(mask[:, None, None], offsets[:, None], 0.0))

    def positions(self, name: str) -> torch.Tensor:
        """World-space segment centers with shape (worlds, segments, 3)."""
        return self._T[:, self._slices[name], :3]

    def velocities(self, name: str) -> torch.Tensor:
        """World-space segment velocities with translation first, angular velocity second."""
        return self._v[:, self._slices[name]]

    def contact_sensor(self, pairs: Sequence[Tuple[str, str, slice]], cutoff: float = 0.002) -> RodContacts:
        """Read each named rigid body's distance to the selected segments of a named rod."""
        if not pairs or cutoff <= 0.0:
            raise ValueError("Rod contact sensors require at least one pair and a positive cutoff")
        return RodContacts(self, pairs, cutoff)
