"""Keypoint residuals, Jacobians and recovery of a known camera and q, on CPU."""

import pytest
import warp as wp

from robokit.costs.cost import VarKey
from robokit.lie.se3 import SE3Var, se3_from_matrix, se3_to_matrix
from robokit.opt.lm.optimizer import LMOptimizerConfig
from robokit.opt.population_solver import PopulationSolver, PopulationSolverConfig, Stage
from robokit.opt.var_values import VarValues
from robokit.robo import Robot


torch = pytest.importorskip("torch")
pytestmark = pytest.mark.torch

keypoint = pytest.importorskip("robokit.helpers.hand_eye_calibration.keypoint_alignment_cost")
project_points = pytest.importorskip("robokit.xform.warp.torch_wrappers").project_points

LINKS = ["base", "arm", "hand", "finger"]


class TestKeypointAlignmentCost:
    @pytest.fixture(autouse=True)
    def scene(self, mesh_robot: Robot):
        """Three views of four link origins from a camera on a moving mount."""
        wp.init()
        self.robot = mesh_robot
        self.K = torch.tensor([[200.0, 0.0, 64.0], [0.0, 200.0, 48.0], [0.0, 0.0, 1.0]])
        self.T = torch.eye(4)
        self.T[:3, 3] = torch.tensor([-0.1, 0.05, 1.2])
        self.q = torch.tensor([[0.3, -0.4]])
        angles = torch.tensor([0.0, 0.2, -0.25])
        self.mounts = torch.eye(4).repeat(3, 1, 1)
        self.mounts[:, 0, 0], self.mounts[:, 0, 1] = angles.cos(), -angles.sin()
        self.mounts[:, 1, 0], self.mounts[:, 1, 1] = angles.sin(), angles.cos()
        self.mounts[:, :3, 3] = torch.tensor([[0.0, 0.0, 0.0], [0.05, -0.03, 0.02], [-0.04, 0.02, 0.05]])
        self.pixels = self._project(self.T, self.q, self.mounts)
        with wp.ScopedDevice("cpu"):  # Warp's default device must match the CPU tensors when a GPU is visible
            yield

    def _project(self, T: torch.Tensor, q: torch.Tensor, mounts: torch.Tensor) -> torch.Tensor:
        """Pixels `[N, P, 2]` of the link origins at camera `T`, joints `q` and mount poses `[N, 4, 4]`."""
        poses = self.robot.forward_kinematics_via_matrix_torch(q)[0]
        points = poses[[self.robot.spec.link_names.index(n) for n in LINKS], :3, 3]
        mounted = torch.einsum("nij,pj->npi", mounts[:, :3, :3], points) + mounts[:, None, :3, 3]
        return project_points(mounted @ T[:3, :3].T + T[:3, 3], self.K[None])

    def _vars(self, T: torch.Tensor, q: torch.Tensor) -> VarValues:
        """Camera `[S, 4, 4]` and joints `[S, J]` in the order the term's Jacobian columns take."""
        camera = SE3Var(se3_from_matrix(wp.from_torch(T.contiguous(), dtype=wp.mat44)))
        return VarValues({VarKey.ROBOT: camera, VarKey.QPOS_OFFSET: self.robot.state(wp.from_torch(q.contiguous()))})

    def _perturbed(self) -> tuple:
        """A camera 2-4 cm and a few degrees off, and joints 0.1-0.15 rad off."""
        T = self.T.clone()
        angle = torch.tensor(0.05)
        T[0, 0], T[0, 2], T[2, 0], T[2, 2] = angle.cos(), angle.sin(), -angle.sin(), angle.cos()
        T[:3, 3] += torch.tensor([0.03, -0.02, 0.04])
        return T, self.q + torch.tensor([0.15, -0.1])

    def test_recovers_camera_and_q(self):
        task = keypoint.KeypointAlignmentCost(self.robot, LINKS, self.pixels, self.K, T_mount_base=self.mounts)
        T, q = self._perturbed()
        config = PopulationSolverConfig(
            stages=[Stage(20, 1, LMOptimizerConfig(lm_lambda=0.01, early_stopping_interval=0))],
            use_early_stopping=False,
            cuda_graph_mode="none",
        )
        best, cost = PopulationSolver([task], config, device="cpu").solve(self._vars(T[None], q))
        assert cost.numpy()[0] < 1e-9
        solved = torch.from_numpy(se3_to_matrix(best.get(VarKey.ROBOT).xyz_wxyz).numpy()[0])
        torch.testing.assert_close(solved, self.T, atol=1e-4, rtol=0)
        torch.testing.assert_close(wp.to_torch(best.get(VarKey.QPOS_OFFSET).q), self.q, atol=1e-4, rtol=0)
