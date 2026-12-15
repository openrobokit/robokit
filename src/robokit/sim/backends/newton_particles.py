# pyright: reportMissingImports=false
"""Newton's implicit MPM solver coupled to rigid bodies through contact proxies."""

from typing import Any, Callable, Sequence, Tuple

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM
from newton.solvers.experimental.coupled import SolverCoupledProxy

from robokit.sim.particles import ParticleMaterial


def build_particles(builder: Any, material: ParticleMaterial):
    """Add the same cloud to each prototype before world replication."""
    SolverImplicitMPM.register_custom_attributes(builder)
    positions = np.asarray(material.positions, dtype=np.float32)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or not np.isfinite(positions).all():
        raise ValueError("particle positions must be a nonempty finite array of shape (particles, 3)")
    count = len(positions)
    mass = 8.0 * material.radius**3 * material.density
    builder.add_particles(
        pos=[wp.vec3(*p) for p in positions],
        vel=[wp.vec3()] * count,
        mass=[mass] * count,
        radius=[material.radius] * count,
        custom_attributes={
            "mpm:friction": [material.friction] * count,
            "mpm:yield_pressure": [material.yield_pressure] * count,
        },
    )


def build_solver(
    model: Any,
    rigid_bodies: Sequence[int],
    rigid_joints: Sequence[int],
    proxy_bodies: Sequence[int],
    colliders: Sequence[int],
    rigid_factory: Callable,
    rigid_substeps: int,
    material: ParticleMaterial,
) -> Tuple[Any, Any, Any]:
    """Partition the bodies and particles while exchanging their contact forces."""
    options = SolverImplicitMPM.Config(
        voxel_size=material.voxel_size,
        grid_type="sparse",
        grid_padding=0,
        max_active_cell_count=material.max_active_cells * model.world_count,
        separate_worlds=True,
        strain_basis="P0",
        collider_basis="pic27",
        max_iterations=24,
        warmstart_mode="particles",
    )
    coupling = SolverCoupledProxy(
        model,
        entries=[
            SolverCoupledProxy.Entry(
                name="rigid", solver=rigid_factory, bodies=list(rigid_bodies), joints=list(rigid_joints),
                substeps=rigid_substeps,
            ),
            SolverCoupledProxy.Entry(
                name="particles", solver=lambda view: SolverImplicitMPM(view, options),
                particles=list(range(model.particle_count)), shapes=list(colliders),
                in_place=True, substeps=material.substeps,
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="rigid", destination="particles", bodies=list(proxy_bodies),
                    mass_scale=material.proxy_mass_scale, mode=material.proxy_mode,
                    collision_pipeline=lambda _: None,
                )
            ],
        ),
    )  # fmt: skip
    pipeline = newton.CollisionPipeline(model, soft_contact_max=0)
    return coupling, coupling.solver("rigid"), pipeline


@wp.kernel
def _reset_particles(
    mask: wp.array(dtype=bool),
    initial: wp.array2d(dtype=wp.vec3),
    positions: wp.array2d(dtype=wp.vec3),
    velocities: wp.array2d(dtype=wp.vec3),
):
    world, particle = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    if mask[world]:
        positions[world, particle] = initial[world, particle]
        velocities[world, particle] = wp.vec3()


class ParticleState:
    """Particle positions and velocities for each simulation world."""

    def __init__(self, model: Any, state: Any, nworld: int):
        self.positions = state.particle_q.reshape((nworld, -1))
        self.velocities = state.particle_qd.reshape(self.positions.shape)
        self._initial = model.particle_q.reshape(self.positions.shape)

    def reset(self, mask: wp.array):
        """Restore the initial positions and zero velocities in the selected worlds."""
        wp.launch(
            _reset_particles, self.positions.shape, inputs=[mask, self._initial, self.positions, self.velocities],
            device=self.positions.device,
        )  # fmt: skip


__all__ = ["ParticleState", "build_particles", "build_solver"]
