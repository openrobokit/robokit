"""Shadow and Allegro reorientation with successive uniformly distributed orientation targets."""

from dataclasses import replace

from robokit.env import Reward, Use
from robokit.tasks.dex.hand_reorient import ALLEGRO_REORIENT, SHADOW_REORIENT, SHADOW_REORIENT_RGB, Reorientation


SHADOW_REORIENT_UNIFORM = replace(
    SHADOW_REORIENT,
    components={"goal": Use(Reorientation, tolerance=0.1, uniform_rotations=True)},
    rewards={"goal_score": Reward(Reorientation.reward, weight=1.0)},
)
ALLEGRO_REORIENT_UNIFORM = replace(
    ALLEGRO_REORIENT,
    components={"goal": Use(Reorientation, tolerance=0.2, uniform_rotations=True)},
    rewards=SHADOW_REORIENT_UNIFORM.rewards,
)
SHADOW_REORIENT_UNIFORM_RGB = replace(
    SHADOW_REORIENT_RGB, components=SHADOW_REORIENT_UNIFORM.components, rewards=SHADOW_REORIENT_UNIFORM.rewards
)


__all__ = ["ALLEGRO_REORIENT_UNIFORM", "SHADOW_REORIENT_UNIFORM", "SHADOW_REORIENT_UNIFORM_RGB"]
