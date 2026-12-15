"""Session-scoped robot fixtures shared across the entire test suite."""

import os
import socket
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import trimesh
import warp as wp
from robot_descriptions.loaders.yourdfpy import load_robot_description

import tests.robot_stubs  # noqa: F401  (before test modules import robot_descriptions models or Hub assets)
from robokit.opt.fused import FusionError
from robokit.robo import Robot
from robokit.robo.robot_spec import RobotSpec


def _torch_available() -> bool:
    try:
        import torch

        torch._dynamo.config.disable = True  # `torch.compile` runs eagerly: faster on CPU, and coverage sees its lines
        return True
    except (ImportError, ValueError, OSError):
        return False


_HAS_TORCH = _torch_available()

# CI runners differ in CPU; a generic CPU target keeps Warp's cached CPU kernels valid on all of them.
if os.environ.get("CI"):
    wp.config.cpu_compiler_flags = ""


def pytest_ignore_collect(collection_path, config):
    """Without torch, skip torch-marked test files, and folders of only those (their conftest may import it)."""
    if _HAS_TORCH:
        return None
    if collection_path.is_dir():
        tests = list(collection_path.rglob("test_*.py"))
    elif collection_path.suffix == ".py" and collection_path.name.startswith("test_"):
        tests = [collection_path]
    else:
        return None
    if tests and all("pytestmark = pytest.mark.torch" in p.read_text() for p in tests):
        return True


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Warp 1.8 and 1.9 fuse nothing, nor 1.10 to 1.12 on CUDA: a test needing a fused problem skips there."""
    report = (yield).get_result()
    if (
        call.excinfo is not None
        and call.excinfo.errisinstance(FusionError)
        and "or newer fuses" in str(call.excinfo.value)
    ):
        report.outcome, report.longrepr = "skipped", (str(item.path), item.location[1] or 0, str(call.excinfo.value))


def pytest_collection_modifyitems(config, items):
    if not _HAS_TORCH:
        for item in items:
            if item.get_closest_marker("torch"):
                item.add_marker(pytest.mark.skip(reason="requires PyTorch"))


@pytest.fixture(autouse=True, scope="session")
def no_network():
    """No test downloads: a connection to anything but this machine raises, locally as in CI."""

    def local_only(connect):
        def call(sock: socket.socket, address):
            host = address[0] if isinstance(address, tuple) else address
            if sock.family in (socket.AF_INET, socket.AF_INET6) and host not in ("127.0.0.1", "::1", "localhost"):
                raise OSError(f"tests must not use the network (connecting to {address}); serve a fixture instead")
            return connect(sock, address)

        return call

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", local_only(socket.socket.connect))
        patch.setattr(socket.socket, "connect_ex", local_only(socket.socket.connect_ex))
        yield


_FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="session")
def panda_robot():
    return Robot.load(load_robot_description("panda_description"))


@pytest.fixture(scope="session")
def g1_robot():
    return Robot.load(load_robot_description("g1_description"))


@pytest.fixture(scope="session")
def ur10_robot():
    return Robot.load(load_robot_description("ur10_description"))


@pytest.fixture(scope="session")
def shadow_hand_robot():
    urdf = _FIXTURES / "shadow_hand_right.urdf"
    return Robot(RobotSpec.parse(urdf, load_meshes=False, mesh_dir=None))


@pytest.fixture(scope="session")
def panda_robot_with_collision():
    return Robot.load(
        load_robot_description("panda_description"),
        load_collision_spheres=True,
        collision_spheres_path=str(_FIXTURES / "franka_collision_spheres.yaml"),
    )


@pytest.fixture(scope="session")
def panda_robot_with_capsules():
    # load_meshes=True fits one capsule per link from the collision meshes (lazily).
    return Robot.load(load_robot_description("panda_description"), load_meshes=True)


@pytest.fixture(scope="session")
def allegro_hand_robot():
    return Robot.load(load_robot_description("allegro_hand_description"))


@pytest.fixture(scope="session")
def robot(request: pytest.FixtureRequest) -> Robot:
    """Robot chosen by indirect parametrization, e.g. `parametrize("robot", ["panda_description"], indirect=True)`."""
    return request.getfixturevalue(request.param.replace("_description", "_robot"))


@pytest.fixture(scope="session")
def device() -> str:
    return "cuda:0" if wp.is_cuda_available() else "cpu"


def box_mesh(half_extent: float, center: Sequence[float] = (0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    """Axis-aligned box with inward-facing normals, the winding the collision tests were written against."""
    box = trimesh.creation.box((2 * half_extent,) * 3).apply_translation(center)
    box.invert()
    return box


def plane_mesh_x(x: float, half_extent: float = 10.0) -> trimesh.Trimesh:
    """Square plane at `x` with its normal along +x."""
    h = half_extent
    return trimesh.Trimesh([[x, -h, -h], [x, h, -h], [x, h, h], [x, -h, h]], [[0, 1, 2], [0, 2, 3]], process=False)


def dense_jacobian(task, var) -> np.ndarray:
    """Assemble a sparse term's weighted Jacobian as a dense `(batch, residual_dim, tangent_dim)` array."""
    pattern = task.compute_sparse_jacobian_pattern(var)
    values = task.compute_weighted_sparse_jacobian_values(var).numpy()
    out = np.zeros((var.batch_size, task.residual_dim, var.tangent_dim), dtype=np.float64)
    np.add.at(out, (slice(None), pattern.row_indices.numpy(), pattern.col_indices.numpy()), values)
    return out
