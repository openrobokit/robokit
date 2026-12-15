from typing import Any, Dict

import numpy as np
import pytest
import trimesh
import warp as wp

from robokit.costs.cost import VarKey
from robokit.costs.dense.force_closure_cost import ForceClosureCost
from robokit.costs.dense.position_cost import PositionCost
from robokit.costs.dense.scene_distance_cost import SceneDistanceCost
from robokit.geom import WarpScene
from robokit.helpers.grasp import ContactVar
from robokit.opt.var_values import VarValues
from robokit.robo import Robot
from robokit.utils.warp_utils import wp_vec7
from tests.opt.test_fused import fused_matches_unfused


class TestForceClosureCost:
    @pytest.mark.parametrize("device_name", ["cpu", "cuda:0"])
    def test_surface_normal_and_force_jacobian(self, panda_robot, device_name: str) -> None:
        if device_name == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("CUDA required")
        device = wp.get_device(device_name)
        radius = 0.1
        scene = WarpScene(1, device).add("sphere", [radius])
        q = wp.from_numpy(panda_robot.spec.zero_q, dtype=wp.float32, device=device)
        T_world_base = wp.from_numpy(
            np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            dtype=wp_vec7,
            device=device,
        )
        state = panda_robot.state(q=q, T_world_base=T_world_base)
        local_points = wp.from_numpy(
            np.array([[[radius, 0.0, 0.0], [0.0, radius, 0.0]]], dtype=np.float32),
            dtype=wp.vec3,
            device=device,
        )
        link_indices = wp.from_numpy(np.zeros((1, 2), dtype=np.int32), dtype=wp.int32, device=device)
        task = ForceClosureCost(
            robot=panda_robot,
            num_contact_points=2,
            warp_meshes=scene,
            contact_force_weights=(2.0, 0.5),
            local_contact_points=local_points,
            contact_points_link_indices=link_indices,
        )

        residual = task.compute_weighted_residual(VarValues({VarKey.ROBOT: state})).numpy()[0]
        np.testing.assert_allclose(residual[:3], [2.0, 0.5, 0.0], atol=1e-6)

        analytic = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state})).numpy()[0, :3, :3]
        finite_difference = np.zeros((3, 3), dtype=np.float32)
        eps = 1.0e-4
        for col_idx in range(3):
            velocity = np.zeros((1, state.tangent_dim), dtype=np.float32)
            velocity[0, col_idx] = eps
            plus = state.integrate(wp.from_numpy(velocity, dtype=wp.float32, device=device))
            velocity[0, col_idx] = -eps
            minus = state.integrate(wp.from_numpy(velocity, dtype=wp.float32, device=device))
            finite_difference[:, col_idx] = (
                task.compute_weighted_residual(VarValues({VarKey.ROBOT: plus})).numpy()[0, :3]
                - task.compute_weighted_residual(VarValues({VarKey.ROBOT: minus})).numpy()[0, :3]
            ) / (2.0 * eps)

        assert np.max(np.abs(analytic)) > 1.0
        np.testing.assert_allclose(analytic, finite_difference, atol=2e-2, rtol=2e-3)

        cost = wp.zeros((1,), dtype=wp.float32, device=device)
        task.compute_weighted_cost_and_gradient(VarValues({VarKey.ROBOT: state}), out_cost=cost)
        np.testing.assert_allclose(cost.numpy(), [2.125], atol=1e-6)

        full_jacobian = task.compute_weighted_jacobian_analytic(VarValues({VarKey.ROBOT: state})).numpy()[0]
        # Radial normals have zero contact torque for a sphere centered at the world origin.
        np.testing.assert_allclose(full_jacobian[3:], 0.0, atol=2e-6)
        gradient = wp.zeros((1, state.tangent_dim), dtype=wp.float32, device=device)
        cost.zero_()
        task.compute_weighted_cost_and_gradient(VarValues({VarKey.ROBOT: state}), out_cost=cost, out_gradient=gradient)
        np.testing.assert_allclose(gradient.numpy()[0], full_jacobian.T @ residual, atol=2e-6)


class TestFusedForceClosureCost:
    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    @pytest.mark.parametrize(("name", "shape"), [("panda", "sphere"), ("g1", "sphere"), ("panda", "mesh")])
    def test_matches_unfused(self, name: str, shape: str, device: str):
        # three contacts on the target links against a sphere (turning normals) or a floor mesh (one face's normal)
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")

        def terms(robot: Robot, links: list, targets: wp.array) -> list:
            B, center = targets.shape[0], np.array([0.4, 0.0, 0.4] if name == "panda" else [0.3, 0.0, 0.9])
            scene = WarpScene(1, device)
            if shape == "sphere":
                pose = np.eye(4, dtype=np.float32)
                pose[:3, 3] = center
                scene.add("sphere", [0.15], poses=wp.array([pose], dtype=wp.mat44, device=device))
            else:
                scene.add("mesh", [trimesh.creation.box((4.0, 4.0, 0.2)).apply_translation((0, 0, -0.1))])
            local = np.tile(np.array([[0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02]], np.float32), (B, 1, 1))
            contact_links = np.tile(np.array([links[c % len(links)] for c in range(3)], np.int32), (B, 1))
            closure = ForceClosureCost(
                robot=robot,
                num_contact_points=3,
                warp_meshes=scene,
                contact_force_weights=(1.0, 0.5, 0.5),
                local_contact_points=wp.array(local, dtype=wp.vec3, device=device),
                contact_points_link_indices=wp.array(contact_links, dtype=wp.int32, device=device),
            )
            return [PositionCost(robot, links, wp.clone(targets), weight=10.0), closure]

        with wp.ScopedDevice(device):
            fused_matches_unfused(name, terms)

    @pytest.mark.parametrize("device", ["cpu", "cuda:0"])
    @pytest.mark.parametrize("name", ["panda", "g1"])
    def test_contact_var(self, name: str, device: str):
        # as grasp/01_basic: a ContactVar's 3 of 6 link points pulled to a floor mesh, the closure balancing them
        if device != "cpu" and not wp.is_cuda_available():
            pytest.skip("no CUDA device")

        def terms(robot: Robot, links: list, targets: wp.array) -> list:
            floor = trimesh.creation.box((4.0, 4.0, 0.2)).apply_translation((0, 0, -0.1))
            scene = WarpScene(1, device).add("mesh", [floor])
            kw: Dict[str, Any] = {
                "robot": robot,
                "warp_meshes": scene,
                "num_contact_points": 3,
                "points_var_key": VarKey.CONTACTS,
            }
            distance = SceneDistanceCost(**kw, weight=1.0, residual_mode="abs")
            closure = ForceClosureCost(**kw, weight=1.0, distance_term=distance)
            return [PositionCost(robot, links, wp.clone(targets), weight=10.0), distance, closure]

        def contacts(robot: Robot, links: list) -> dict:
            points = np.array([[0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03], [-0.03, 0, 0], [0, -0.03, 0], [0, 0, -0.03]])
            on = np.array([links[i % len(links)] for i in range(6)])
            return {VarKey.CONTACTS: ContactVar(points, on, 16, 3, switch_probability=0.0, seed=1, device=device)}

        with wp.ScopedDevice(device):
            fused_matches_unfused(name, terms, make_data=contacts)
