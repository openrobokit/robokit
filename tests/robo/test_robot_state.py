import numpy as np
import pytest
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description

from robokit.robo import Robot
from robokit.robo.robot_spec_tensors import RobotSpecTensors
from robokit.utils.warp_utils import wp_vec7


class TestAccept:
    @pytest.mark.regression("#319")
    def test_accept_floating_base_stale_fk(self, panda_robot):
        base = np.tile(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32), (3, 1))
        moved = base + np.array([0.5, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        dst = panda_robot.state(q=wp.zeros((3, 8), dtype=wp.float32), T_world_base=wp.from_numpy(base, dtype=wp_vec7))
        src = panda_robot.state(
            q=wp.full((3, 8), 0.1, dtype=wp.float32), T_world_base=wp.from_numpy(moved, dtype=wp_vec7)
        )
        assert not dst.is_fk_computed

        dst.accept(wp.from_numpy(np.array([1, 0, 1], dtype=np.int32)), src)

        assert np.allclose(dst.q.numpy(), [[0.1] * 8, [0.0] * 8, [0.1] * 8])
        assert np.allclose(dst.T_world_base.numpy(), [moved[0], base[1], moved[2]])


class TestLazyTransformBuffers:
    @pytest.mark.parametrize("trajectory", [False, True])
    @pytest.mark.parametrize("floating", [False, True])
    @pytest.mark.parametrize("requires_grad", [False, True])
    def test_unevaluated_copies(self, panda_robot: Robot, trajectory: bool, floating: bool, requires_grad: bool):
        shape = (3, 2, 8) if trajectory else (3, 8)
        q = wp.array(np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 100, requires_grad=requires_grad)
        base = wp.array(np.broadcast_to([0, 0, 0, 1, 0, 0, 0], (*shape[:-1], 7)).copy(), dtype=wp_vec7)
        state = panda_robot.state(q=q, T_world_base=base if floating else None)
        indices = wp.array([2, 0], dtype=wp.int32)
        copies = [state.clone(), state.view(2), state.flatten(), state.gather(indices)]
        for copy in [state, *copies]:
            assert "T_world_joint" not in copy.__dict__
            assert "T_world_link" not in copy.__dict__
            assert copy.q.requires_grad == requires_grad
        np.testing.assert_array_equal(copies[0].q.numpy(), q.numpy())
        np.testing.assert_array_equal(copies[1].q.numpy(), q.numpy()[:2])
        np.testing.assert_array_equal(copies[2].q.numpy(), q.numpy().reshape((-1, 8)))
        np.testing.assert_array_equal(copies[3].q.numpy(), q.numpy()[[2, 0]])
        assert copies[0].q.ptr != q.ptr
        panda_robot.forward_kinematics(copies[3])
        assert "T_world_joint" not in state.__dict__
        assert "T_world_link" not in state.__dict__

    @pytest.mark.parametrize("trajectory", [False, True])
    def test_copies_and_shared_views(self, panda_robot: Robot, trajectory: bool):
        shape = (3, 2, 8) if trajectory else (3, 8)
        state = panda_robot.state(q=wp.array(np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 100))
        view, flat = state.view(2), state.flatten()
        for name in ("T_world_joint", "T_world_link"):
            assert name not in state.__dict__
            assert getattr(view, name).ptr == getattr(state, name).ptr
            assert getattr(flat, name).ptr == getattr(state, name).ptr
        panda_robot.forward_kinematics(state)
        clone = state.clone()
        indices = wp.array([2, 0], dtype=wp.int32)
        gathered = state.gather(indices, q_only=False)
        for name in ("T_world_joint", "T_world_link"):
            expected = getattr(state, name).numpy()
            np.testing.assert_array_equal(getattr(view, name).numpy(), expected[:2])
            np.testing.assert_array_equal(getattr(flat, name).numpy(), expected.reshape((-1, *expected.shape[-2:])))
            np.testing.assert_array_equal(getattr(clone, name).numpy(), expected)
            np.testing.assert_array_equal(getattr(gathered, name).numpy(), expected[[2, 0]])
            assert getattr(clone, name).ptr != getattr(state, name).ptr
        assert clone.is_fk_computed
        assert gathered.is_fk_computed
        q_only = state.gather(indices)
        assert "T_world_joint" not in q_only.__dict__
        assert "T_world_link" not in q_only.__dict__
        panda_robot.forward_kinematics(q_only)
        np.testing.assert_array_equal(q_only.T_world_link.numpy(), gathered.T_world_link.numpy())
        cold = panda_robot.state(q=wp.zeros(shape, dtype=wp.float32))
        cold.gather(indices, out=gathered, q_only=False)
        for name in ("T_world_joint", "T_world_link"):
            np.testing.assert_array_equal(getattr(gathered, name).numpy(), getattr(cold, name).numpy()[[2, 0]])
        assert not gathered.is_fk_computed

    @pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph replay requires a GPU")
    def test_cuda_graph_replays(self, panda_robot: Robot):
        state = panda_robot.state(q=wp.zeros((2, 2, 8), dtype=wp.float32, device="cuda:0"))
        view = state.view(1)
        panda_robot.forward_kinematics(view)
        pointers = (view.T_world_joint.ptr, view.T_world_link.ptr)
        with wp.ScopedCapture(device=state.device) as capture:
            panda_robot.forward_kinematics(view)
        state.q.fill_(0.2)
        wp.capture_launch(capture.graph)
        wp.synchronize()
        expected = panda_robot.forward_kinematics(panda_robot.state(q=state.q)).T_world_link.numpy()[:1]
        np.testing.assert_array_equal(view.T_world_link.numpy(), expected)
        assert pointers == (view.T_world_joint.ptr, view.T_world_link.ptr)


class TestTrialIntegrate:
    @pytest.mark.skipif(not wp.is_cuda_available(), reason="the kinematics launch moves trials on CUDA warps")
    @pytest.mark.parametrize("floating", [False, True])
    @pytest.mark.parametrize("frames", [1, 3])
    def test_matches_integrate_then_forward_kinematics(
        self, panda_robot_with_collision: Robot, floating: bool, frames: int
    ):
        robot, rng, device = panda_robot_with_collision, np.random.default_rng(0), "cuda:0"
        shape = (4, frames, robot.num_actuated_joints) if frames > 1 else (4, robot.num_actuated_joints)
        base = None
        if floating:
            pose = np.tile(np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], np.float32), (*shape[:-1], 1))
            base = wp.array(pose, dtype=wp_vec7, device=device)
        src = robot.state(q=wp.array(rng.uniform(-1, 1, shape).astype(np.float32), device=device), T_world_base=base)
        src.clamp_q_on_integrate = True
        velocity = wp.array(rng.normal(size=(4, src.tangent_dim)).astype(np.float32), device=device)
        mask = wp.array((rng.random(src.tangent_dim) > 0.2).astype(np.float32), device=device)
        results = []
        for keeps_kinematics in (True, False):
            out = src.clone()
            if keeps_kinematics:  # the trial below refreshes them in the kinematics launch
                assert robot.forward_kinematics(out).S_world is not None
            applied = wp.zeros_like(velocity)
            src.integrate(velocity, out=out, tangent_mask=mask, out_velocity=applied)
            assert out.is_fk_computed == keeps_kinematics
            if not keeps_kinematics:  # integrate, then the forward kinematics on their own
                assert out.S_world is not None
                robot.forward_kinematics(out)
            results.append([x.numpy() for x in (out.q, applied, out.T_world_base, out.T_world_link, out.S_world)])
        for fused, plain in zip(*results):
            np.testing.assert_array_equal(fused, plain)


class TestSpecTensors:
    def test_capsules_lazy(self):
        # the spec's tensors are built up front, but the capsules' fit waits for its first use
        robot = Robot.load(load_robot_description("panda_description"), load_meshes=True)
        tensors = RobotSpecTensors(robot.spec, "cuda:0" if wp.is_cuda_available() else "cpu")  # (uncached)
        assert "_link_capsules" not in robot.spec.__dict__
        radii = tensors.link_capsule_radii.numpy()
        np.testing.assert_array_equal(radii, robot.spec.link_capsule_radii.astype(np.float32))
        assert radii.max() > 0
