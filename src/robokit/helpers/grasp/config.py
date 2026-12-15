"""Robot-free GraspOptimizerConfig: terms and solver; build via `GraspOptimizer(config, robot, contact_points, ...)`."""

from dataclasses import dataclass, field
from typing import List, Optional, Union

from robokit.opt.gd.optimizer import AnnealedGDConfig
from robokit.opt.optimizer import Context, ResidualCost
from robokit.opt.population_solver import PopulationSolverConfig


class GraspContext(Context):
    """Values a `GraspOptimizer` gives its term templates."""

    TARGET = 0
    """The objects to grasp, a `WarpScene` with one scene per grasp group: contacts and touching links reach it."""
    SCENE = 1
    """The collision scene: the targets and their obstacles; the target scene without one."""
    SCENE_INDICES = 2
    """Each grasp group's scene `(num_scenes,)`, so grasps run scene-major."""
    FINE = 3
    """The targets' exact geometry, for later stages and the ranking to plan on; the target scene without one."""


@dataclass
class GraspStage:
    """A solve refining the previous one's seeds, e.g. a grasp closing onto the contacts of its pre-grasp."""

    terms: List[ResidualCost]
    """Cost templates, as `GraspOptimizerConfig.terms`."""
    solver: PopulationSolverConfig
    """Its schedule; the width of its first `Stage` is the seeds per grasp it refines."""
    keep: int = 0
    """If positive, only each grasp's best `keep` seeds by `GraspOptimizerConfig.rank` enter it."""
    hold_wrist: bool = False
    """Move only the fingers."""


@dataclass
class GraspRank:
    """Seed ranking: the worst disturbance-wrench error, plus 1000 if a contact misses or penetrates."""

    wrench: ResidualCost
    """A `GraspWrenchCost` template whose "qp" energy scores the grasp."""
    collisions: List[ResidualCost] = field(default_factory=list)
    """Penetration templates (margin 0, weight 1): their largest residual is the deepest penetration (m)."""
    max_distance: float = 0.01
    """Mean contact distance (m) above which a grasp misses."""
    max_penetration: float = 0.001
    """Penetration (m) above which a grasp collides."""


@dataclass
class GraspOptimizerConfig:
    """Robot-free grasp optimization; build it with `GraspOptimizer(config, robot, contact_points, target)`.

    Example:
        >>> from robokit.helpers.grasp import presets
        >>> [term.name for term in presets.annealed_gd.terms]
        ['distance', 'force_closure', 'joint_limit', 'scene_collision', 'self_collision']
    """

    terms: List[ResidualCost] = field(default_factory=list)
    """Cost templates; `GraspContext` lists their inputs, and a `SceneDistanceCost` sets the contacts per grasp."""
    solver: Union[AnnealedGDConfig, PopulationSolverConfig] = field(default_factory=AnnealedGDConfig)
    """Annealed GD over poses and contacts, or a population (e.g. LM) whose `ContactSamplerConfig` redraws them."""
    switch_probability: float = 0.5
    """Chance each annealed step proposes fresh contacts for a grasp; 0 leaves them to a sampler."""
    base_step_scale: float = 1e-4
    """The hand pose step's exp-map epsilon (`RobotState.base_step_scale`)."""
    stages: List[GraspStage] = field(default_factory=list)
    """Solves after the first (`terms`, `solver`), each on the previous one's seeds (its first `Stage`'s width)."""
    rank: Optional[GraspRank] = None
    """Ranks the seeds a stage keeps and, after the last stage, each grasp's best; None: the last solve's cost."""
    squeeze: float = 0.0
    """If positive, how far (m) `GraspOptimizer.squeeze_q` presses the last stage's wrench contacts into the object."""

    def add(self, term: ResidualCost, *, name: Optional[str] = None) -> "GraspOptimizerConfig":
        term.name = name or term.name or term.cost_name
        self.terms.append(term)
        return self

    def term(self, name: str) -> ResidualCost:
        """Return the term added under `name`, so a caller can tune a preset."""
        for term in self.terms:
            if term.name == name:
                return term
        raise KeyError(f"No grasp term named {name!r}.")


__all__ = ["GraspContext", "GraspOptimizerConfig", "GraspRank", "GraspStage"]
