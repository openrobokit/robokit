"""Dexmate Vega-1 + bimanual Sharpa Wave hand assets; the combined URDF spans three subtrees, so fetch all three."""

import re
from pathlib import Path
from typing import TYPE_CHECKING, Dict

from robokit.assets import fetch
from robokit.assets.robots.end_effectors.sharpa_hand import REST_Q_LEFT as SHARPA_REST_Q_LEFT
from robokit.assets.robots.end_effectors.sharpa_hand import REST_Q_RIGHT as SHARPA_REST_Q_RIGHT
from robokit.assets.robots.humanoids.vega_1 import REST_Q as VEGA_REST_Q


if TYPE_CHECKING:
    from robokit.robo import Robot


_DIR = fetch(
    [
        "robots/robot_description/assembly/vega_sharpa/**",
        "robots/robot_description/humanoids/vega_1/**",
        "robots/robot_description/end_effectors/sharpa_hand/**",
        "robots/robot_mj_description/assembly/vega_sharpa/**",
        "robots/collision_spheres/vega_sharpa/**",
        "robots/collision_spheres/vega_sharpa_mj/**",
        "robots/contact_points/vega_sharpa_mj/**",
        "robots/contact_points/vega_sharpa_mj_left/**",
        "robots/self_collision/vega_sharpa/**",
    ]
)
URDF_PATH: Path = _DIR / "robots/robot_description/assembly/vega_sharpa/vega_sharpa.urdf"
COLLISION_SPHERE_PATH: Path = _DIR / "robots/collision_spheres/vega_sharpa/collision_spheres.yaml"
SPHERE_SELF_COLLISION_IGNORE_PATH: Path = _DIR / "robots/self_collision/vega_sharpa/ignore.sphere.yml"
MJ_ASSEMBLY_DIR: Path = _DIR / "robots/robot_mj_description/assembly/vega_sharpa"
MJ_COLLISION_SPHERE_PATH: Path = _DIR / "robots/collision_spheres/vega_sharpa_mj/collision_spheres.yaml"
MJ_CONTACT_POINTS_DIR: Path = _DIR / "robots/contact_points/vega_sharpa_mj"
MJ_CONTACT_POINTS_LEFT_DIR: Path = _DIR / "robots/contact_points/vega_sharpa_mj_left"
CAPSULE_SELF_COLLISION_IGNORE_PATH: Path = _DIR / "robots/self_collision/vega_sharpa/ignore.capsule.yml"
REST_Q: Dict[str, float] = {**VEGA_REST_Q, **SHARPA_REST_Q_RIGHT, **SHARPA_REST_Q_LEFT}


def upper_body_urdf() -> str:
    """The Vega-1 + Sharpa URDF in which only `DexmateDriver`'s joints move; the wheels and hands are fixed at zero.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)  # downloads the robot's assets
        >>> upper_body_urdf().count('type="fixed"') > upper_body_urdf().count('type="revolute"')
        True
    """
    return re.sub(
        r'<joint name="([^"]+)" type="(revolute|continuous|prismatic)">',
        lambda m: (
            m.group(0)
            if re.fullmatch(r"(torso|head|[LR]_arm)_j\d+", m.group(1))
            else f'<joint name="{m.group(1)}" type="fixed">'
        ),
        URDF_PATH.read_text(),
    )


def load_upper_body(load_meshes: bool = False) -> "Robot":
    """`upper_body_urdf`'s model with its collision spheres and self-collision ignore list, for planning moves.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)  # downloads the robot's assets
        >>> len(load_upper_body().spec.actuated_joint_names)
        20
    """
    from robokit.robo import Robot

    return Robot.load(
        upper_body_urdf(),
        mesh_dir=URDF_PATH.parent,
        load_meshes=load_meshes,
        load_collision_spheres=True,
        collision_spheres_path=str(COLLISION_SPHERE_PATH),
        self_collision_ignore_path=str(SPHERE_SELF_COLLISION_IGNORE_PATH),
    )
