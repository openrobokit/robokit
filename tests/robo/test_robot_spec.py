import copy
from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.robo import Robot
from robokit.xform.numpy import pose7_to_tf_mat


class TestRobotSpec:
    def test_mimic_joint_names(self):
        urdf_str = """<robot name="mimic_robot">
    <link name="base"/>
    <joint name="joint1" type="revolute">
        <parent link="base"/>
        <child link="link1"/>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.57" upper="1.57" effort="10.0" velocity="1.0"/>
    </joint>
    <link name="link1"/>
    <joint name="joint2" type="revolute">
        <parent link="link1"/>
        <child link="link2"/>
        <origin xyz="0.1 0 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.57" upper="1.57" effort="10.0" velocity="1.0"/>
        <mimic joint="joint1" multiplier="2.0" offset="0.1"/>
    </joint>
    <link name="link2"/>
</robot>"""
        robot = Robot.load(urdf_str)
        assert robot.spec.num_actuated_joints == 1
        assert robot.spec.actuated_joint_names == ["joint1"]
        assert robot.spec.has_mimic_joints is True
        assert robot.spec.mimic_joint_names == ["joint2"]

    def test_fixed_mimic_joint_has_no_thread(self):
        # a fixed joint keeping its mimic tag (Talos's grippers): no fused thread, the threads the moving joints
        urdf_str = """<robot name="fixed_mimic">
    <link name="base"/>
    <joint name="joint1" type="revolute">
        <parent link="base"/>
        <child link="link1"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.57" upper="1.57" effort="10.0" velocity="1.0"/>
    </joint>
    <link name="link1"/>
    <joint name="joint2" type="fixed">
        <parent link="link1"/>
        <child link="link2"/>
        <origin xyz="0.1 0 0" rpy="0 0 0"/>
        <mimic joint="joint1" multiplier="2.0" offset="0.1"/>
    </joint>
    <link name="link2"/>
</robot>"""
        spec = Robot.load(urdf_str).spec
        assert spec.mimic_actuated_joint_indices.tolist() == [-1, 0]
        assert spec.joint_threads.tolist() == [0, -1]
        assert spec.parent_actuated_joint_indices.tolist() == [-1]

    def test_base_and_ee_link_names(self):
        urdf_str = """<robot name="chain_robot">
    <link name="base"/>
    <joint name="joint1" type="revolute">
        <parent link="base"/>
        <child link="link1"/>
        <origin xyz="0 0 0.1" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="10.0" velocity="1.0"/>
    </joint>
    <link name="link1"/>
    <joint name="joint2" type="revolute">
        <parent link="link1"/>
        <child link="link2"/>
        <origin xyz="0 0 0.1" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="10.0" velocity="1.0"/>
    </joint>
    <link name="link2"/>
    <joint name="joint3" type="revolute">
        <parent link="link2"/>
        <child link="link3"/>
        <origin xyz="0 0 0.1" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.14" upper="3.14" effort="10.0" velocity="1.0"/>
    </joint>
    <link name="link3"/>
</robot>"""
        # auto-detected from URDF string
        robot = Robot.load(urdf_str)
        assert robot.spec.base_link_name == "base"
        assert robot.spec.ee_link_names == ["link3"]

        # explicit base_link_name
        robot_sub = Robot.load(urdf_str, base_link_name="link1")
        assert robot_sub.spec.base_link_name == "link1"
        assert robot_sub.spec.ee_link_names == ["link3"]
        assert set(robot_sub.spec.link_names) == {"link1", "link2", "link3"}

        # explicit ee_link_names
        robot_ee = Robot.load(urdf_str, ee_link_names=["link2"])
        assert robot_ee.spec.base_link_name == "base"
        assert robot_ee.spec.ee_link_names == ["link2"]
        assert set(robot_ee.spec.link_names) == {"base", "link1", "link2"}

        # both base_link_name and ee_link_names
        robot_both = Robot.load(urdf_str, base_link_name="link1", ee_link_names=["link2"])
        assert robot_both.spec.base_link_name == "link1"
        assert robot_both.spec.ee_link_names == ["link2"]
        assert set(robot_both.spec.link_names) == {"link1", "link2"}

    def test_floating_root_joint_is_skipped(self):
        """A floating joint from a world link places the base, as callers do: the robot starts at its child."""
        urdf_str = """<robot name="floating">
    <link name="world"/>
    <joint name="float" type="floating"><parent link="world"/><child link="base"/></joint>
    <link name="base"/>
    <joint name="joint1" type="revolute">
        <parent link="base"/>
        <child link="link1"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.0" upper="1.0" effort="10.0" velocity="1.0"/>
    </joint>
    <link name="link1"/>
</robot>"""
        spec = Robot.load(urdf_str).spec
        assert spec.base_link_name == "base"
        assert spec.actuated_joint_names == ["joint1"]

    def test_robot_load_without_joints(self):
        robot = Robot.load('<robot name="single"><link name="base"/></robot>')
        assert robot.spec.joint_names == []
        assert robot.spec.joint_axes.shape == (0, 3)
        assert robot.spec.base_link_name == "base"
        assert robot.spec.ee_link_names == ["base"]

    def test_add_fixed_link(self):
        """A tcp 10 cm out, tilted 0.3 rad: its FK is the hand times the offset, its Jacobian via the adjoint."""
        hand_robot = Robot.load(load_robot_description("panda_description"))
        c, s = np.cos(0.3), np.sin(0.3)
        T_hand_tcp = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0.1], [0, 0, 0, 1]], dtype=np.float64)
        robot = Robot(hand_robot.spec.add_fixed_link("tcp", "panda_hand", T_hand_tcp))
        assert robot.spec.num_actuated_joints == hand_robot.spec.num_actuated_joints
        assert robot.spec != hand_robot.spec.add_fixed_link("tcp", "panda_hand", np.eye(4))  # spec-keyed caches part
        q = np.array([0.3, -0.5, 0.2, -2.0, 0.1, 1.6, 0.4, 0.02], np.float32)
        state = robot.compute_motion_subspace(robot.state(q=wp.from_numpy(q[None], dtype=wp.float32)))
        hand, tcp = robot.link_names.index("panda_hand"), robot.link_names.index("tcp")
        T_world_hand, T_world_tcp = (
            pose7_to_tf_mat(state.get_T_world_link(i).numpy()[0]).astype(np.float64) for i in (hand, tcp)
        )
        np.testing.assert_allclose(T_world_tcp, T_world_hand @ T_hand_tcp, atol=1e-5, rtol=0)
        T_tcp_hand = np.linalg.inv(T_hand_tcp)
        R, t = T_tcp_hand[:3, :3], T_tcp_hand[:3, 3]
        t_cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        adjoint = np.block([[R, t_cross @ R], [np.zeros((3, 3)), R]])  # twists are (linear, angular)
        J_hand, J_tcp = (state.get_link_jacobian(i, "body").numpy()[0].copy() for i in (hand, tcp))  # CPU views alias
        np.testing.assert_allclose(J_tcp, adjoint @ J_hand, atol=1e-5, rtol=0)

    def test_set_spheres_leave_an_equal_spec_alone(self, panda_robot_with_collision: Robot, device: str):
        """Spheres set on one spec move its own tensors alone; its hash and equality (no sphere values) stay."""
        spec = panda_robot_with_collision.spec
        a, b = (
            replace(
                spec,
                local_collision_sphere_centers=spec.local_collision_sphere_centers.copy(),
                collision_sphere_radii=spec.collision_sphere_radii.copy(),
            )
            for _ in range(2)
        )
        cache, key = {a: 1}, hash(a)  # (a spec-keyed cache)
        tensors = [
            (x.get_tensors(device).collision_sphere_radii, x.get_tensors(device).link_bounding_sphere_radii)
            for x in (a, b)
        ]
        before = [x.numpy().copy() for x in tensors[1]]
        radii = a.collision_sphere_radii.copy()
        radii[0] += 0.5
        a.set_collision_spheres(a.local_collision_sphere_centers, radii, device)
        np.testing.assert_array_equal(tensors[0][0].numpy(), radii.astype(np.float32))
        for now, then in zip(tensors[1], before):
            np.testing.assert_array_equal(now.numpy(), then)
        assert b.get_tensors(device).collision_sphere_radii is tensors[1][0]
        assert (a.sphere_revision, b.sphere_revision) == (1, 0)
        assert copy.deepcopy(a).get_tensors(device) is not a.get_tensors(device)  # (a copy builds its own)
        assert hash(a) == key == hash(replace(a))
        assert a == replace(a) == b
        assert cache[replace(a)] == cache[b] == 1  # (found by an equal spec, moved or not)
        assert all(x.get_tensors_torch().spec is x for x in (a, b))  # (its own spheres, not an equal spec's)

    def test_set_spheres_on_a_derived_spec_leave_its_source_alone(self, panda_robot_with_collision: Robot, device: str):
        """Spheres grown on an `add_fixed_link` copy (arrays shared) leave its source's numpy, tensors and revision."""
        spec = panda_robot_with_collision.spec
        names = (
            "local_collision_sphere_centers",
            "collision_sphere_radii",
            "local_link_bounding_sphere_centers",
            "link_bounding_sphere_radii",
        )
        a = replace(
            spec,
            local_collision_sphere_centers=spec.local_collision_sphere_centers.copy(),
            collision_sphere_radii=spec.collision_sphere_radii.copy(),
        )  # (the fixture's arrays untouched if it fails)
        tensors = a.get_tensors(device)
        before = [getattr(a, n).copy() for n in names] + [getattr(tensors, n).numpy().copy() for n in names]
        b = a.add_fixed_link("tcp", "panda_hand", np.eye(4))
        radii = b.collision_sphere_radii + 0.5
        b.set_collision_spheres(b.local_collision_sphere_centers, radii, device)
        after = [getattr(a, n) for n in names] + [getattr(tensors, n).numpy() for n in names]
        for now, then in zip(after, before):
            np.testing.assert_array_equal(now, then)
        assert (a.sphere_revision, b.sphere_revision) == (0, 1)
        np.testing.assert_array_equal(b.collision_sphere_radii, radii)
        np.testing.assert_array_equal(b.get_tensors(device).collision_sphere_radii.numpy(), radii.astype(np.float32))

    def test_set_spheres_restored_give_the_built_bounds(self, panda_robot_with_collision: Robot):
        """Spheres grown and restored give back each link's bound as built; one off, a derived spec bounds it alike."""
        spec = panda_robot_with_collision.spec
        spec = replace(
            spec,
            local_collision_sphere_centers=spec.local_collision_sphere_centers.copy(),
            collision_sphere_radii=spec.collision_sphere_radii.copy(),
        )
        centers, radii = spec.local_collision_sphere_centers.copy(), spec.collision_sphere_radii.copy()
        built = spec.local_link_bounding_sphere_centers.copy(), spec.link_bounding_sphere_radii.copy()
        spec.set_collision_spheres(centers, radii + 0.1)
        spec.set_collision_spheres(centers, radii)
        np.testing.assert_allclose(spec.local_link_bounding_sphere_centers, built[0], atol=1e-6)
        np.testing.assert_allclose(spec.link_bounding_sphere_radii, built[1], atol=1e-6)
        xy = np.array([[0.0, -0.2], [-0.1, 0.0], [0.1, 0.0], [0.0, 0.15]], np.float32)  # (four on the hand)
        four = replace(
            spec,
            local_collision_sphere_centers=np.c_[xy, np.zeros(4, np.float32)],
            collision_sphere_radii=np.full(4, 0.01, np.float32),
            collision_spheres_link_indices=np.full(4, spec.link_names.index("panda_hand"), np.int32),
        )
        four.set_collision_spheres(four.local_collision_sphere_centers, np.array([-1e9, 0.01, 0.01, 0.01]))
        derived = four.add_fixed_link("tcp", "panda_hand", np.eye(4))  # (its bounds built anew: Ritter's first off)
        n = four.num_links
        np.testing.assert_allclose(
            derived.local_link_bounding_sphere_centers[:n], four.local_link_bounding_sphere_centers
        )
        np.testing.assert_allclose(derived.link_bounding_sphere_radii[:n], four.link_bounding_sphere_radii)

    def test_set_spheres_reach_each_device_by_any_name(self, panda_robot_with_collision: Robot):
        """Spheres set on "cuda" reach the tensors built for its GPU's full name; those set on the CPU reach both."""
        if not wp.is_cuda_available():
            pytest.skip("no CUDA device")
        spec = panda_robot_with_collision.spec
        spec = replace(
            spec,
            local_collision_sphere_centers=spec.local_collision_sphere_centers.copy(),
            collision_sphere_radii=spec.collision_sphere_radii.copy(),
        )
        gpu, cpu = spec.get_tensors(str(wp.get_device("cuda"))), spec.get_tensors("cpu")  # (warm: the scene term's)
        assert spec.get_tensors("cuda") is gpu
        radii = spec.collision_sphere_radii.copy()
        for name, grown in (("cuda", 0.15), ("cpu", 0.25)):
            radii[0] = grown
            spec.set_collision_spheres(spec.local_collision_sphere_centers, radii, name)
            for tensors in (gpu, cpu):
                np.testing.assert_array_equal(tensors.collision_sphere_radii.numpy(), radii)
                np.testing.assert_allclose(tensors.link_bounding_sphere_radii.numpy(), spec.link_bounding_sphere_radii)


if __name__ == "__main__":
    test_robot_load()
    test_robot_load_with_base_and_ee()
    test_robot_load_with_base_only()
    test_robot_load_with_ee_only()
    test_mimic_joint_names()
    test_link_ancestor_links_mask()
    test_base_and_ee_link_names()
    test_robot_load_without_joints()
