"""SimMPC presets, one per task: `SimMPC(presets.fr3_push, env, FR3_PUSH)`; a robot's own noise goes in `ctrl_std`."""

from dataclasses import replace

import numpy as np

from robokit.helpers.sim_mpc.config import SimMPCConfig
from robokit.opt.ilqr_optimizer import ILQROptimizerConfig
from robokit.opt.lstsq import lstsq_numpy


def spline_basis(steps: int, nodes: int = 6) -> np.ndarray:
    """A quadratic not-a-knot spline through `nodes` nodes over `steps` steps, as a `(steps + 1, nodes)` basis.

    Example:
        >>> basis = spline_basis(25)
        >>> basis.shape, bool(np.allclose(basis.sum(1), 1.0))
        ((26, 6), True)
    """
    x, xs = np.linspace(0, steps, nodes), np.arange(steps + 1.0)
    knots = np.r_[x[0] - (x[1] - x[0]) / 2, (x[1:] + x[:-1]) / 2, x[-1] + (x[-1] - x[-2]) / 2]
    n, h, dt = len(knots), np.diff(knots), x - knots[:-1]
    A = np.diag(np.r_[1.0, 2 * dt[1:] - dt[1:] ** 2 / h[1:] - dt[:-1] ** 2 / h[:-1] + h[:-1], 1.0])
    A += np.diag(np.r_[-(1 + h[0] / h[1]), dt[1:] ** 2 / h[1:]], 1) + np.diag(np.r_[h[0] / h[1], np.zeros(n - 3)], 2)
    A += np.diag(np.r_[h[:-1] - 2 * dt[:-1] + dt[:-1] ** 2 / h[:-1], -(1 + h[-1] / h[-2])], -1)
    A += np.diag(np.r_[np.zeros(n - 3), h[-1] / h[-2]], -2)
    i = np.clip(np.digitize(xs, knots) - 1, 0, n - 2)
    t, hi, di = xs - knots[i], h[i], dt[i]
    zero = np.zeros((1, nodes))
    slopes = lstsq_numpy(A, np.r_[zero, 2 * np.diff(np.eye(nodes), axis=0), zero])
    b0, b1 = slopes[i], slopes[i + 1]
    basis = np.eye(nodes)[i] - b0 * di[:, None] - (b1 - b0) * (di**2 / (2 * hi))[:, None] + b0 * t[:, None]
    return basis + (b1 - b0) * (t**2 / (2 * hi))[:, None]


# --- tracking a reference motion ---
# by name: the bases' slides 1 cm and turns 3.5 mrad (`PHYSICS_MJCF_RIGHT`'s, SPIDER's XHand's), fingers 0.1 rad
_HAND_STD = {r"_pos_[xyz]$|_t[xyz]_link": 0.01, r"_rot_[xyz]$|_(roll|pitch|yaw)_link": 0.0035, "": 0.1}
hand_retargeting = SimMPCConfig.preset(  # hands on their objects, any hand: 448 draws twice, 1.5 s ahead, the cheapest 10%
    "tracking", num_samples=448, horizon_steps=150, ctrl_steps=10, max_iterations=2, first_node_noise=1.0,
    temperature=0.02, elite_ratio=0.1, wide_ratio=0.5, wide_scale=3.0, noise_decay=0.5, interpolation="cubic",
    ctrl_std=_HAND_STD,
)  # fmt: skip
hand_retargeting_slow = replace(  # the smoothest: 2 s ahead three times, replanned every 0.05 s (4x the planning)
    hand_retargeting, horizon_steps=200, ctrl_steps=5, max_iterations=3
)
hand_retargeting_fast = SimMPCConfig.preset(  # 56 draws twice, 0.5 s ahead, the cheapest 20%; rollouts `HOI_TRACKING_FAST`
    "tracking", num_samples=56, horizon_steps=50, ctrl_steps=10, max_iterations=2, first_node_noise=1.0,
    temperature=0.02, elite_ratio=0.2, wide_ratio=0.75, wide_scale=3.0, noise_decay=0.5, interpolation="cubic",
    ctrl_std=_HAND_STD,
)  # fmt: skip
full_body = replace(  # a humanoid with hands (20_full_body: fingers 0.1): 224 draws, 1.5 s ahead, linear
    hand_retargeting, num_samples=224, max_iterations=3, noise_decay=1.0, interpolation="linear", ctrl_std=0.05
)
demo_repair = SimMPCConfig.preset(  # 1 s plans of the arm's offsets, refined twice
    "tracking", num_samples=512, horizon_steps=500, node_steps=125, ctrl_steps=125, max_iterations=2,
    terminal_scale=10.0, ctrl_std=np.r_[[0.015] * 7, 0, 0],
)  # fmt: skip

# --- whole-body locomotion ---
g1_climb = SimMPCConfig.preset("locomotion")
g1_carry = SimMPCConfig.preset("locomotion", max_iterations=4)  # a 0.8 s plan refined 4 times, replanned every 0.1 s
g1_amass = SimMPCConfig.preset(  # a 0.8 s plan refined 6 times, replanned every 0.1 s
    "locomotion", horizon_steps=48, node_steps=6, ctrl_steps=6, max_iterations=6
)
g1_mimic = SimMPCConfig.preset(  # Unitree's gains: a 0.8 s plan refined 4 times every 0.1 s, wide, its noise refit
    "locomotion", num_samples=1024, max_iterations=4, ctrl_std=0.3, first_node_noise=1.0, wide_ratio=0.25,
    wide_scale=3.0, std_gamma=0.5, std_range=(0.3, 3.0),
)  # fmt: skip
h1_jog = SimMPCConfig.preset(  # replanned every step over a 0.5 s horizon of 6 spline nodes
    "locomotion", horizon_steps=25, ctrl_steps=1, elite_ratio=0.2, clamp_draws=True, interpolation=spline_basis(25)
)
go2_jump = SimMPCConfig.preset(  # the DIAL benchmark's config at 0.6x its 2048 draws: a 0.4 s horizon of 6 nodes
    "locomotion", num_samples=1229, horizon_steps=20, node_steps=4, ctrl_steps=1, max_iterations=12,
    elite_ratio=0.02, std_growth=0.9**-4, noise_decay=0.5, interpolation=spline_basis(20),
)  # fmt: skip
# iLQR's, not SimMPC's: 20 iterations a plan, with no CUDA graph, whose capture alone takes 50 s
g1_flip = ILQROptimizerConfig(
    max_iter=20, improve=True, feedback_search=False, feedback_cap=0.1, min_regularization=1.0, cuda_graph_mode="none"
)

# --- in-hand manipulation ---
cube = SimMPCConfig.preset(  # a 0.9 s plan, 0.3 s nodes, refined twice, wide noise to keep it from stalling
    "in_hand", horizon_steps=180, node_steps=60, ctrl_steps=12, ctrl_std=0.12
)
cube_leap = SimMPCConfig.preset(  # the old LEAP cube example's 0.8 s plan at 10 ms, kept for its speed
    "in_hand", num_samples=64, horizon_steps=80, node_steps=27, ctrl_steps=5, ctrl_std=0.2
)
pen = SimMPCConfig.preset("in_hand")  # the task's 0.5 s plan
coin = SimMPCConfig.preset(  # a whole flip (0.88 s) at the sim's step (coarser ones lose the coin), 3 iterations
    "in_hand", horizon_steps=176, node_steps=50, ctrl_steps=12, max_iterations=3, noise_decay=0.6, elite_ratio=0.2,
    clamp_draws=True,
)  # fmt: skip
# one iteration of 512 draws a plan, weighted by their cheapest 10%
cap = SimMPCConfig.preset("in_hand", num_samples=512, max_iterations=1, elite_ratio=0.1)
screwdriver = SimMPCConfig.preset(  # a 0.5 s plan refined twice
    "in_hand", horizon_steps=50, node_steps=12, ctrl_steps=4, elite_ratio=0.2
)
screw_holder = SimMPCConfig(  # a 0.5 s plan refined twice: the arm follows its references, the ring and pinky idle
    num_samples=128, horizon_steps=100, node_steps=25, ctrl_steps=8, max_iterations=2, interpolation="cubic",
    terminal_scale=1.0, ctrl_std=np.r_[[0.0] * 7, [0.09] * 13, [0.09 * 0.2] * 9],
)  # fmt: skip
# its first plan and each twirl's first get 6 iterations; the arm explores a little while it carries
screw_table = replace(screw_holder, max_iterations=6, ctrl_std=np.r_[[0.001] * 7, [0.09] * 13, [0.09 * 0.2] * 9])

# --- arms ---
fr3_push = SimMPCConfig(  # sample the pusher's planar velocity, a 0.5 s plan refined once
    num_samples=64, horizon_steps=50, node_steps=17, ctrl_steps=10, max_iterations=1, interpolation="cubic",
    terminal_scale=1.0, ctrl_std=np.r_[0.3, 0.3, [0] * 5],
)  # fmt: skip
fr3_balance = SimMPCConfig(  # sample joint velocities: a 0.6 s plan refined twice
    num_samples=1400, horizon_steps=60, node_steps=20, ctrl_steps=5, max_iterations=2, interpolation="cubic",
    terminal_scale=1.0, ctrl_std=0.3,
)  # fmt: skip


__all__ = [
    "cap",
    "coin",
    "cube",
    "cube_leap",
    "demo_repair",
    "fr3_balance",
    "fr3_push",
    "g1_amass",
    "g1_carry",
    "g1_climb",
    "g1_flip",
    "g1_mimic",
    "go2_jump",
    "h1_jog",
    "hand_retargeting",
    "hand_retargeting_fast",
    "hand_retargeting_slow",
    "pen",
    "screw_holder",
    "screw_table",
    "screwdriver",
    "spline_basis",
]
