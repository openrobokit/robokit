"""Find the distance from each point to the nearest of a set of target points, with one Warp thread per point."""

from typing import Optional

import numpy as np
import warp as wp


@wp.kernel
def _nearest_distance_kernel(
    points: wp.array(dtype=wp.vec3), targets: wp.array(dtype=wp.vec3), distances: wp.array(dtype=float)
):
    i = wp.tid()
    best = float(1e30)
    for j in range(targets.shape[0]):
        best = wp.min(best, wp.length_sq(points[i] - targets[j]))
    distances[i] = wp.sqrt(best)


def nearest_point_distances(points: np.ndarray, targets: np.ndarray, device: Optional[str] = None) -> np.ndarray:
    """Return the distance from each point to its nearest target point, as a KD-tree query would.

    Args:
        points: Query points, shape (..., 3).
        targets: Target points, such as a mesh's vertices, shape (M, 3).
        device: Warp device; the default device if None.

    Returns:
        The distances, shape (...), in float32.

    Example:
        >>> import numpy as np
        >>> nearest_point_distances(np.array([[0.0, 0.0, 2.0]]), np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]]))
        array([0.5], dtype=float32)
    """
    flat = np.asarray(points, np.float32).reshape(-1, 3)
    dev = wp.get_device(device)
    distances = wp.empty(len(flat), dtype=float, device=dev)
    wp.launch(
        _nearest_distance_kernel,
        len(flat),
        inputs=[
            wp.array(flat, dtype=wp.vec3, device=dev),
            wp.array(np.asarray(targets, np.float32), dtype=wp.vec3, device=dev),
        ],
        outputs=[distances],
        device=dev,
    )
    return distances.numpy().reshape(np.shape(points)[:-1])
