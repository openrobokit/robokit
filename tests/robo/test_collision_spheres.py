import numpy as np
import warp as wp

from robokit.lie.se3 import se3_apply
from robokit.utils.warp_utils import wp_vec7


def _reference_collision_sphere_centers_world(
    T_world_link: np.ndarray,
    local_collision_sphere_centers: np.ndarray,
    collision_spheres_link_indices: np.ndarray,
) -> np.ndarray:
    num_elements = T_world_link.shape[0]
    num_spheres = local_collision_sphere_centers.shape[0]

    T_world_sphere_np = T_world_link[:, collision_spheres_link_indices]
    T_world_sphere = wp.from_numpy(T_world_sphere_np.reshape(-1, 7), dtype=wp_vec7)

    local_points_tiled = np.tile(local_collision_sphere_centers, (num_elements, 1))
    world_points = se3_apply(T_world_sphere, wp.from_numpy(local_points_tiled, dtype=wp.vec3))
    world_points_np = world_points.numpy().reshape(num_elements, num_spheres, 3)

    return world_points_np


class TestCollisionSpheres:
    def test_world_collision_spheres_batch_shape_and_values(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        state = robot.forward_kinematics(robot.state(q=robot.sample_q(num_samples=4)))
        state = robot.transform_collision_spheres(state)
        world_centers_np = state.collision_sphere_centers_world.numpy()

        assert world_centers_np.shape == (4, robot.spec.local_collision_sphere_centers.shape[0], 3)

        T_world_link_np = state.T_world_link.numpy().reshape(state.num_elements, robot.spec.num_links, 7)
        ref = _reference_collision_sphere_centers_world(
            T_world_link_np,
            robot.spec.local_collision_sphere_centers.astype(np.float32),
            robot.spec.collision_spheres_link_indices.astype(np.int32),
        )

        assert np.allclose(world_centers_np, ref, atol=1e-5)

    def test_world_collision_spheres_invalidation_on_integrate(self, panda_robot_with_collision):
        robot = panda_robot_with_collision
        state = robot.forward_kinematics(robot.state())
        state = robot.transform_collision_spheres(state)
        _ = state.collision_sphere_centers_world
        assert state.is_collision_spheres_computed

        velocity = wp.zeros((state.batch_size, state.tangent_dim), dtype=wp.float32, device=state.q.device)
        next_state = state.integrate(velocity)

        assert not next_state.is_collision_spheres_computed

        next_state = robot.forward_kinematics(next_state)
        next_state = robot.transform_collision_spheres(next_state)
        assert next_state.is_collision_spheres_computed
        assert next_state.collision_sphere_centers_world.numpy().shape[0] == next_state.num_elements

    def test_link_bounding_spheres_lazy_field(self, panda_robot_with_collision):
        spec = panda_robot_with_collision.spec
        bound_centers = spec.local_link_bounding_sphere_centers
        bound_radii = spec.link_bounding_sphere_radii

        assert bound_centers.shape == (spec.num_links, 3)
        assert bound_radii.shape == (spec.num_links,)

        # every loaded collision sphere lies within its link's bounding sphere
        centers = spec.local_collision_sphere_centers
        radii = spec.collision_sphere_radii
        link_indices = spec.collision_spheres_link_indices
        for i in range(len(radii)):
            link = int(link_indices[i])
            dist = float(np.linalg.norm(centers[i] - bound_centers[link]))
            assert dist + float(radii[i]) <= float(bound_radii[link]) + 1e-5
