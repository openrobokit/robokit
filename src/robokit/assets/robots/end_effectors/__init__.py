"""End-effector (hand/gripper) asset modules; for the dex tasks' hands, their `DEX_*` data read by name."""

import importlib
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple

import numpy as np


if TYPE_CHECKING:
    from robokit.sim import Sim


NAMES = ("sharpa", "wuji", "xhand", "leap")
"""The dex tasks' hands; "allegro" and "inspire" also have `DEX_*` data."""
ASSETS = {"sharpa": "sharpa_hand", "wuji": "wuji_hand_2_2", "xhand": "xhand", "leap": "leap_hand",
          "allegro": "allegro_hand", "inspire": "inspire_hand"}  # fmt: skip
"""Each hand's asset module here; its retargeting preset has its name."""
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def hand_module(name: str) -> ModuleType:
    """The asset module of hand `name` (`ASSETS`), its assets fetched."""
    if name not in ASSETS:
        raise ValueError(f"unknown hand {name!r}: one of {tuple(ASSETS)}")
    return importlib.import_module(f"{__name__}.{ASSETS[name]}")


def fingers(hand: ModuleType) -> Tuple[str, ...]:
    """The fingers `hand` has, thumb first."""
    return tuple(f for f in FINGERS if f in hand.DEX_TIPS_RIGHT)


def physics_spec(hand: ModuleType, sides: Sequence[str] = ("right",)) -> Any:
    """Its physics MJCF for `sides`: one hand's, or ("right", "left"): the left attached to the right's.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)
        >>> spec = physics_spec(hand_module("sharpa"), ("right", "left"))
        >>> {"right_palm", "left_palm"} <= {b.name for b in spec.bodies}
        True
    """
    import mujoco  # pyright: ignore[reportMissingImports]

    spec = mujoco.MjSpec.from_file(str(getattr(hand, f"PHYSICS_MJCF_{sides[0].upper()}")))
    for side in sides[1:]:
        spec.attach(
            mujoco.MjSpec.from_file(str(getattr(hand, f"PHYSICS_MJCF_{side.upper()}"))),
            frame=spec.worldbody.add_frame(),
        )
    return spec


def dex_spec(hand: ModuleType, path: Optional[Path] = None) -> Any:
    """Its `DEX_MJCF_RIGHT` (or `path`), absolute mesh paths, each finger's geoms named `_<finger>_` (`SupportCost`'s).

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)
        >>> spec = dex_spec(hand_module("xhand"))
        >>> sum("_middle_" in g.name for g in spec.geoms) > 0
        True
    """
    import mujoco  # pyright: ignore[reportMissingImports]

    from robokit.sim import build_sim

    path = path or hand.DEX_MJCF_RIGHT
    spec = mujoco.MjSpec.from_file(str(path))
    for mesh in spec.meshes:  # absolute mesh paths, so the viewer's copy finds them
        mesh.file = str(path.parent / spec.meshdir / mesh.file)
    spec.meshdir = ""
    model = spec.compile()
    finger = {model.body(b).name: FINGERS[f] for b, f in enumerate(finger_of(hand, model)) if f >= 0}
    for k, geom in enumerate(spec.geoms):
        f = finger.get(geom.parent.name, "")
        if f and f"_{f}_" not in geom.name and (geom.contype or geom.conaffinity):
            geom.name = f"{geom.name or geom.parent.name}_{f}_{k}"
    qpos = np.clip(0.0, model.jnt_range[:, 0], model.jnt_range[:, 1])  # bodies that touch at rest never collide
    sim = build_sim(model, "mujoco", 1, cpu_state=True, data={"qpos": qpos})  # XHand's palm and knuckles
    touching = {tuple(sorted(model.geom_bodyid[g])) for g in sim.contacts()["geom"]}
    for a, b in sorted(touching):
        spec.add_exclude(bodyname1=model.body(a).name, bodyname2=model.body(b).name)
    return spec


def finger_of(hand: ModuleType, model: Any) -> np.ndarray:
    """Each body's finger (from its knuckle out), its index in `FINGERS`, or -1: the palm, metacarpals, the world.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_ASSETS)
        >>> sharpa = hand_module("sharpa")
        >>> model = dex_spec(sharpa).compile()
        >>> int(finger_of(sharpa, model)[model.body("right_index_PP").id])
        1
    """
    owner = np.full(model.nbody, -1)
    for f, (tip, _) in hand.DEX_TIPS_RIGHT.items():  # from the knuckle's first joint out to the tip
        flex = hand.DEX_FLEX_RIGHT[f]
        joints = [model.joint(j).id for j in (flex, hand.DEX_ABD_RIGHT.get(f, flex))]
        base, b, i = set(model.jnt_bodyid[joints]), model.body(tip).id, FINGERS.index(f)
        while not base <= set(np.flatnonzero(owner == i)):
            owner[b], b = i, model.body_parentid[b]
    for b in range(1, model.nbody):  # and what hangs off them, such as tip frames
        owner[b] = owner[b] if owner[b] >= 0 else owner[model.body_parentid[b]]
    return owner


def tip_positions(hand: ModuleType, sim: "Sim", world: int = 0) -> np.ndarray:
    """Each finger's tip in `sim`'s world `world`, `(len(fingers(hand)), 3)`."""
    xpos, xmat, model = sim.data.xpos.numpy()[world], sim.data.xmat.numpy()[world], sim.mjm
    tips = [hand.DEX_TIPS_RIGHT[f] for f in fingers(hand)]
    return np.array([xpos[model.body(b).id] + xmat[model.body(b).id] @ p for b, p in tips])
