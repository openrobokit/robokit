"""Backend-neutral transform utilities (pure torch/numpy, no warp kernels): coords, look-at, 6D rotation, 3x3 math."""

# The look-at follows PyTorch3D's `cameras.py`, the 6D rotation Zhou et al. 2019.

import re
from typing import TYPE_CHECKING, List, Literal, Union, overload

import numpy as np
from jaxtyping import Float


if TYPE_CHECKING:
    import torch


COMMON_COORDS = {
    "opencv": "x: right, y: down, z: front",
    "opengl": "x: right, y: up, z: back",
    "sapien": "x: front, y: left, z: up",  # https://sapien.ucsd.edu/docs/latest/tutorial/basic/hello_world.html#viewer
}

# Note it doesn't matter if `right` correspond to [1, 0, 0], the resulted matrix is the same
DIRECTIONS = {
    "right": np.array([1, 0, 0], dtype=np.float32),
    "left": np.array([-1, 0, 0], dtype=np.float32),
    "up": np.array([0, -1, 0], dtype=np.float32),
    "down": np.array([0, 1, 0], dtype=np.float32),
    "front": np.array([0, 0, 1], dtype=np.float32),
    "back": np.array([0, 0, -1], dtype=np.float32),
}


@overload
def coord_conversion(
    src_spec: str, dst_spec: str, check_handness: bool = ..., *, return_tensors: Literal["pt"]
) -> "Float[torch.Tensor, '3 3']": ...
@overload
def coord_conversion(
    src_spec: str, dst_spec: str, check_handness: bool = ..., *, return_tensors: Literal["np"]
) -> Float[np.ndarray, "3 3"]: ...
def coord_conversion(
    src_spec: str, dst_spec: str, check_handness: bool = True, return_tensors: Literal["np", "pt"] = "np"
) -> "Union[Float[np.ndarray, '3 3'], Float[torch.Tensor, '3 3']]":
    """Construct a rotation matrix based on given source and destination coordinate specifications.

    Args:
        src_spec: Source coordinate specification, e.g., "x: right, y: down, z: front" or "opencv".
        dst_spec: Destination coordinate specification, e.g., "x: right, y: up, z: back" or "opengl".
        check_handness: If True, checks if the rotation matrix preserves right-handedness.
        return_tensors: Return type of the rotation matrix, either "np" for NumPy array or "pt" for PyTorch tensor.

    Returns:
        A 3x3 rotation matrix converting coordinates from the source to the destination specification.

    Examples:
        >>> coord_conversion("opencv", "opengl")
        array([[ 1.,  0.,  0.],
               [ 0., -1.,  0.],
               [ 0.,  0., -1.]], dtype=float32)
        >>> coord_conversion("x: front, y: left, z: up", "x: left, y: up, z: front")
        array([[0., 1., 0.],
               [0., 0., 1.],
               [1., 0., 0.]], dtype=float32)
        >>> coord_conversion("x: right, y: down, z: front", "x: left, y: up, z: front")
        array([[-1.,  0.,  0.],
               [ 0., -1.,  0.],
               [ 0.,  0.,  1.]], dtype=float32)
        >>> coord_conversion("x: left, y: up, z: front", "x: front, y: left, z: up", return_tensors="pt")
        tensor([[0., 0., 1.],
                [1., 0., 0.],
                [0., 1., 0.]])
    """

    def parse_spec(spec: str) -> List[str]:
        spec = spec.strip().lower()
        coord = COMMON_COORDS.get(spec, spec)
        # use regex to parse the coordinate specification
        pattern = r"\s*(x|y|z)\s*:\s*(\w+)\s*"
        matches = re.findall(pattern, coord)
        if len(matches) != 3:
            raise ValueError(f"Invalid coordinate specification: '{spec}'.")
        dirs = dict(matches)
        if set(dirs.keys()) != {"x", "y", "z"}:
            raise ValueError(f"Invalid coordinate specification: '{spec}'.")
        return [dirs["x"], dirs["y"], dirs["z"]]

    src_dirs = parse_spec(src_spec)
    dst_dirs = parse_spec(dst_spec)

    src_basis = np.stack([DIRECTIONS[dir] for dir in src_dirs])
    dst_basis = np.stack([DIRECTIONS[dir] for dir in dst_dirs])

    rot_mat = dst_basis @ src_basis.T

    if check_handness and np.linalg.det(rot_mat) < 0:
        raise RuntimeWarning("The rotation matrix is not right-handed.")

    if return_tensors == "pt":
        import torch

        return torch.from_numpy(rot_mat).float()
    elif return_tensors == "np":
        return rot_mat.astype(np.float32)
    else:
        raise ValueError(f"Invalid return_tensors: '{return_tensors}'")


def look_at_rotation(
    camera_position: "Float[torch.Tensor, '*batch 3']",
    at: "Float[torch.Tensor, '*batch 3']",
    up: "Float[torch.Tensor, '*batch 3']",
) -> "Float[torch.Tensor, '*batch 3 3']":
    """Camera-to-world rotation in OpenGL coords (x right, y up, z backward); column-major, unlike pytorch3d.

    Args:
        camera_position: position of the camera in world coordinates
        at: position of the object in world coordinates
        up: vector specifying the up direction in the world coordinate frame.

    Returns:
        R: rotation matrices of shape [..., 3, 3]

    Example:
        >>> import torch
        >>> R = look_at_rotation(torch.tensor([0.0, 0.0, 5.0]), torch.zeros(3), torch.tensor([0.0, 1.0, 0.0]))
        >>> torch.allclose(R, torch.eye(3))  # camera on +z looking at the origin
        True
    """
    import torch
    import torch.nn.functional as F

    dtype, device = camera_position.dtype, camera_position.device
    at, up = torch.broadcast_to(at, camera_position.shape), torch.broadcast_to(up, camera_position.shape)
    z_axis = F.normalize(camera_position - at, eps=1e-5, dim=-1)
    x_axis = F.normalize(torch.cross(up, z_axis, dim=-1), eps=1e-5, dim=-1)
    is_close = torch.isclose(x_axis, torch.tensor(0.0, dtype=dtype, device=device), atol=5e-3)
    is_close = is_close.all(dim=-1, keepdim=True)
    if is_close.any():
        # `up` is nearly parallel to `z_axis`; use the world axis least aligned with `z_axis` as a stand-in `up`.
        eye = torch.eye(3, dtype=dtype, device=device)
        least_aligned = z_axis.abs().argmin(dim=-1)
        alt_up = eye[least_aligned]
        alt_x = F.normalize(torch.cross(alt_up, z_axis, dim=-1), eps=1e-5, dim=-1)
        x_axis = torch.where(is_close, alt_x, x_axis)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=-1), eps=1e-5, dim=-1)
    rot_mat = torch.cat((x_axis[..., None, :], y_axis[..., None, :], z_axis[..., None, :]), dim=-2)
    return rot_mat.transpose(-2, -1)


def rotation_6d_to_matrix(d6: "Float[torch.Tensor, '... 6']") -> "Float[torch.Tensor, '... 3 3']":
    """Convert 6D rotation representation to rotation matrix via Gram-Schmidt.

    Args:
        d6: 6D rotation representation, shape [..., 6].

    Returns:
        Rotation matrices, shape [..., 3, 3].

    Example:
        >>> import torch
        >>> d6 = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        >>> rotation_6d_to_matrix(d6)
        tensor([[1., 0., 0.],
                [0., 1., 0.],
                [0., 0., 1.]])
    """
    import torch
    import torch.nn.functional as F

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(rot_mat: "Float[torch.Tensor, '... 3 3']") -> "Float[torch.Tensor, '... 6']":
    """Convert rotation matrix to 6D representation by dropping the last row.

    Args:
        rot_mat: Rotation matrices, shape [..., 3, 3].

    Returns:
        6D rotation representation, shape [..., 6].

    Example:
        >>> import torch
        >>> rot_mat = torch.eye(3)
        >>> matrix_to_rotation_6d(rot_mat)
        tensor([1., 0., 0., 0., 1., 0.])
    """
    batch_dim = rot_mat.size()[:-2]
    return rot_mat[..., :2, :].clone().reshape((*batch_dim, 6))


def matmul3(
    A: "Float[torch.Tensor, '... 3 3']", B: "Float[torch.Tensor, '... 3 3']"
) -> "Float[torch.Tensor, '... 3 3']":
    """`A @ B` elementwise: torch.compile fuses it (batched 3x3 `@` is ~30x slower there) and it stays exact under TF32.

    Example:
        >>> import torch
        >>> A, B = torch.randn(5, 3, 3), torch.randn(5, 3, 3)
        >>> torch.allclose(matmul3(A, B), A @ B, atol=1e-6)
        True
    """
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def matvec3(A: "Float[torch.Tensor, '... 3 3']", v: "Float[torch.Tensor, '... 3']") -> "Float[torch.Tensor, '... 3']":
    """`A @ v` elementwise, as `matmul3`.

    Example:
        >>> import torch
        >>> A, v = torch.randn(5, 3, 3), torch.randn(5, 3)
        >>> torch.allclose(matvec3(A, v), (A @ v[..., None])[..., 0], atol=1e-6)
        True
    """
    return (A * v[..., None, :]).sum(-1)


def yaw_matrix(rot_mat: "Float[torch.Tensor, '... 3 3']") -> "Float[torch.Tensor, '... 3 3']":
    """The rotations about z by each rotation's heading (its x axis projected onto the xy plane).

    Example:
        >>> import math, torch
        >>> c, s = math.cos(0.3), math.sin(0.3)
        >>> R_yaw = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        >>> R_pitch = torch.tensor(
        ...     [[math.cos(0.2), 0.0, math.sin(0.2)], [0.0, 1.0, 0.0], [-math.sin(0.2), 0.0, math.cos(0.2)]]
        ... )
        >>> torch.allclose(yaw_matrix(R_yaw @ R_pitch), R_yaw, atol=1e-6)
        True
    """
    import torch

    fx, fy = rot_mat[..., 0, 0], rot_mat[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s, o = fx / n, fy / n, torch.zeros_like(n)
    return torch.stack((c, -s, o, s, c, o, o, o, o + 1), -1).unflatten(-1, (3, 3))


def quaternion_to_matrix(q_wxyz: "Float[torch.Tensor, '... 4']") -> "Float[torch.Tensor, '... 3 3']":
    """Quaternions, normalized first, to rotation matrices, elementwise (any float dtype; torch.compile fuses it).

    Example:
        >>> import torch
        >>> quaternion_to_matrix(torch.tensor([2.0, 0.0, 0.0, 2.0])).round(decimals=6)  # 90 degrees about z
        tensor([[ 0., -1.,  0.],
                [ 1.,  0.,  0.],
                [ 0.,  0.,  1.]])
    """
    import torch

    w, x, y, z = (q_wxyz / torch.linalg.vector_norm(q_wxyz, dim=-1, keepdim=True).clamp_min(1e-12)).unbind(-1)
    m = (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))  # fmt: skip
    return torch.stack(m, -1).unflatten(-1, (3, 3))


def matrix_to_quaternion(rot_mat: "Float[torch.Tensor, '... 3 3']") -> "Float[torch.Tensor, '... 4']":
    """Rotation matrices to quaternions with w >= 0 (the largest-diagonal branch), elementwise.

    Example:
        >>> import torch
        >>> R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        >>> torch.allclose(matrix_to_quaternion(R), torch.tensor([0.7071068, 0.0, 0.0, 0.7071068]))
        True
    """
    import torch

    m00, m01, m02, m10, m11, m12, m20, m21, m22 = rot_mat.flatten(-2).unbind(-1)
    qw, qx = (1 + m00 + m11 + m22).clamp_min(1e-10).sqrt() / 2, (1 + m00 - m11 - m22).clamp_min(1e-10).sqrt() / 2
    qy, qz = (1 - m00 + m11 - m22).clamp_min(1e-10).sqrt() / 2, (1 - m00 - m11 + m22).clamp_min(1e-10).sqrt() / 2
    cands = torch.stack((torch.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
                         torch.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
                         torch.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
                         torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1)), -2)  # fmt: skip
    idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = torch.gather(cands, -2, idx[..., None, None].expand((*idx.shape, 1, 4)))[..., 0, :]
    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_matrix(axis_angle: "Float[torch.Tensor, '... 3']") -> "Float[torch.Tensor, '... 3 3']":
    """Rotation vectors to rotation matrices (Rodrigues), elementwise.

    Example:
        >>> import math, torch
        >>> torch.allclose(
        ...     axis_angle_to_matrix(torch.tensor([0.0, 0.0, math.pi / 2])),
        ...     quaternion_to_matrix(torch.tensor([1.0, 0.0, 0.0, 1.0])),
        ...     atol=1e-6,
        ... )
        True
    """
    import torch

    th2 = (axis_angle * axis_angle).sum(-1, keepdim=True)
    th, small = torch.sqrt(th2 + 1e-12), th2 < 1e-8
    a = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-12))
    x, y, z = axis_angle.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).unflatten(-1, (3, 3))
    return torch.eye(3, device=axis_angle.device) + a[..., None] * K + b[..., None] * matmul3(K, K)


def matrix_to_axis_angle(rot_mat: "Float[torch.Tensor, '... 3 3']") -> "Float[torch.Tensor, '... 3']":
    """Rotation matrices to rotation vectors, with finite gradients at the identity.

    Example:
        >>> import torch
        >>> v = torch.tensor([0.1, -0.2, 0.3])
        >>> torch.allclose(matrix_to_axis_angle(axis_angle_to_matrix(v)), v, atol=1e-6)
        True
    """
    import torch

    q = matrix_to_quaternion(rot_mat)
    v = q[..., 1:]
    sin_half = (v * v).sum(-1, keepdim=True).clamp_min(1e-30).sqrt()
    scale = 2 * torch.atan2(sin_half, q[..., :1]) / (sin_half + 1e-12)
    return v * torch.where(sin_half < 1e-6, 2.0 / q[..., :1].clamp_min(1e-6), scale)


__all__ = [
    "axis_angle_to_matrix",
    "coord_conversion",
    "look_at_rotation",
    "matmul3",
    "matrix_to_axis_angle",
    "matrix_to_quaternion",
    "matrix_to_rotation_6d",
    "matvec3",
    "quaternion_to_matrix",
    "rotation_6d_to_matrix",
    "yaw_matrix",
]
