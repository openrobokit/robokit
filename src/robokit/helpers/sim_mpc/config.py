"""Settings for the SimMPC planner, built with `SimMPC(config, env)`."""

from dataclasses import dataclass
from typing import Any, Literal, Optional, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class SimMPCConfig:
    """SimMPC's settings; times are in env steps.

    Example:
        >>> config = SimMPCConfig(num_samples=64, horizon_steps=30)
        >>> config.num_samples, config.node_steps
        (64, 50)
    """

    ctrl_std: Any = 0.1
    """Node noise per action: one value, one per action, or by name (`{regex: value}`, the first that matches)."""
    num_samples: int = 512
    """Rollouts per world per iteration, the plan itself first; fill the GPU (about 512) before adding iterations."""
    horizon_steps: int = 300
    """Steps each rollout simulates and scores."""
    node_steps: int = 50
    """Steps between nodes, the points the actions are interpolated through."""
    ctrl_steps: int = 100
    """Steps executed per plan; a multiple of `node_steps` keeps shifted nodes exact."""
    max_iterations: int = 4
    """Sampling iterations per plan."""
    std_growth: float = 1.0
    """Node noise grows from `ctrl_std` at the first free node to this multiple at the horizon's last."""
    noise_decay: float = 1.0
    """Iteration `i` draws at `noise_decay**i` times the node noise, annealing as DIAL-MPC does."""
    clamp_draws: bool = False
    """Clamp each draw's nodes to the action's command bounds about its reference (`mdp.ReferenceTarget`)."""
    elite_ratio: float = 0.0
    """If positive, plans move to the weighted mean of this cheapest share of draws at its cost spread, as in CEM."""
    wide_ratio: float = 0.0
    """Share of each plan's first-iteration draws taken at `wide_scale` times the node noise, as predictive sampling."""
    wide_scale: float = 6.0
    """The node noise multiple of `wide_ratio`'s draws."""
    std_gamma: float = 0.0
    """Share of the draws' weighted spread each iteration moves the node noise toward, as CEM refits it."""
    std_range: Optional[Tuple[float, float]] = None
    """If set, each plan starts from the last plan's refit noise scale (`std_gamma`), clipped to this range."""
    interpolation: Union[Literal["linear", "cubic", "zero"], np.ndarray] = "linear"
    """Node interpolation or a `(steps, num_nodes)` basis of per-step node weights; "zero" also draws the first node."""
    first_node_noise: Union[float, np.ndarray] = 0.0
    """The first node's share of the node noise: 0 keeps the action executed now; 1 redraws it."""
    temperature: float = 0.2
    """Softmax temperature in units of each plan's draw-cost standard deviation; lower follows the cheapest draws."""
    terminal_scale: float = 10.0
    """A reward's cost scale at the horizon's last step, times its running scale, unless it sets its own `terminal`."""
    seed: int = 0
    """Seed of the node draws."""
    cuda_graph_mode: Literal["none", "step"] = "step"
    """"step" replays one captured graph per env step; "none" launches every kernel."""

    @classmethod
    def preset(cls, family: Literal["tracking", "locomotion", "in_hand"], **overrides: Any) -> "SimMPCConfig":
        """A task family's starting settings, `overrides` on top; each weighs a reward's last step like the others.

        Args:
            family: `tracking` (a reference motion, as SPIDER), `locomotion` (whole body) or `in_hand` (dexterous).
            overrides: Fields set over the family's.

        Example:
            >>> config = SimMPCConfig.preset("in_hand", num_samples=256)
            >>> config.num_samples, config.horizon_steps, config.interpolation
            (256, 100, 'cubic')
        """
        draws, horizon, nodes, replan, own = {
            "tracking": (1024, 200, 50, 25, {"max_iterations": 4}),  # 100 Hz: 2 s ahead, 0.5 s nodes, every 0.25 s
            "locomotion": (2048, 40, 5, 5, {"ctrl_std": 0.05}),  # 50 Hz: 0.8 s ahead, 0.1 s nodes, every 0.1 s
            "in_hand": (128, 100, 25, 8, {"interpolation": "cubic"}),  # 200 Hz: 0.5 s ahead, 0.125 s nodes, every 40 ms
        }[family]
        steps = {"num_samples": draws, "horizon_steps": horizon, "node_steps": nodes, "ctrl_steps": replan}
        return cls(**{"terminal_scale": 1.0, "max_iterations": 2, **steps, **own, **overrides})
