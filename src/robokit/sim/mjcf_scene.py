"""MuJoCo scenes from robokit robot files: robots at given transforms, a light, a floor or a curriculum terrain."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple, Union, cast
from xml.etree.ElementTree import Element, SubElement, tostring

import mujoco  # pyright: ignore[reportMissingImports]
import numpy as np

from robokit.assets import RUNS_DIR


if TYPE_CHECKING:
    from robokit.sim.base import Sim


def build_robot_spec(path: Union[str, Path], prefix: str = "", body: str = "") -> mujoco.MjSpec:
    """Load an MJCF or URDF robot into a spec with prefixed names; `body` keeps only that subtree, e.g. one ALOHA arm.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "arm.xml"
        >>> _ = path.write_text(
        ...     '<mujoco><worldbody><body><joint name="joint1"/><geom size=".1"/></body></worldbody></mujoco>'
        ... )
        >>> build_robot_spec(path, prefix="left/").compile().joint(0).name
        'left/joint1'
    """
    source = mujoco.MjSpec.from_file(str(path))
    if str(path).endswith(".urdf"):
        source.meshdir = ""  # a URDF's mesh paths are relative to it already: no `<mujoco>` meshdir on top (H1, H1-2)
    robot = mujoco.MjSpec()
    source.option = robot.option
    root = source.body(body) if body else source.worldbody.first_body()
    robot.worldbody.add_frame().attach_body(root, prefix, "")
    return robot


def build_scene_spec(
    robots: Sequence[Tuple[mujoco.MjSpec, Sequence[float]]] = (), floor: bool = True, timestep: float = 0.005
) -> mujoco.MjSpec:
    """Build a scene spec: implicitfast, a light, a floor if `floor`, each `(robot, T_world_base)` at its 7D transform.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import tempfile
        >>> path = Path(tempfile.mkdtemp()) / "arm.xml"
        >>> _ = path.write_text(
        ...     '<mujoco><worldbody><body><joint name="joint1"/><geom size=".1"/></body></worldbody></mujoco>'
        ... )
        >>> model = build_scene_spec([(build_robot_spec(path), (0, 0, 0, 1, 0, 0, 0))]).compile()
        >>> model.joint(0).name, model.geom("floor").type[0] == mujoco.mjtGeom.mjGEOM_PLANE
        ('joint1', True)
    """
    spec = mujoco.MjSpec()
    spec.option.timestep = timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    if floor:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    for robot, T_world_base in robots:
        robot.option = spec.option
        frame = spec.worldbody.add_frame(pos=T_world_base[:3], quat=T_world_base[3:])
        frame.attach_body(robot.worldbody.first_body(), "", "")
    return spec


@dataclass(frozen=True)
class SceneConfig:
    """A scene's geometry and physics settings for `apply`; a field at its default changes nothing.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> spec = mujoco.MjSpec.from_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
        >>> SceneConfig().apply(spec).to_xml() == spec.to_xml()
        True
        >>> SceneConfig(timestep=0.01).apply(spec).option.timestep
        0.01
    """

    # geometry
    max_hull_vertices: int = -1  # each mesh's convex hull's most vertices
    qpos_ref: Optional[np.ndarray] = None  # (T, nq): only the `<pair>`s that come within `reach` m along it remain
    reach: float = 0.02  # m
    collide: str = ""  # only the geoms whose name (else their body's) fully matches this regex collide
    condim: int = 0  # contacts of at most this many dimensions
    condim_geoms: str = ""  # `condim` only for the geoms whose name (else their body's) fully matches this regex
    min_timeconst: float = 0.0  # contacts' and equalities' solref time constants at least this, s
    min_impedance_width: float = 0.0  # contacts' and equalities' solimp widths at least this, m
    # physics
    timestep: float = 0.0  # s
    integrator: Optional[mujoco.mjtIntegrator] = None
    cone: Optional[mujoco.mjtCone] = None  # friction cones
    impratio: float = 0.0  # frictional to normal constraint impedance
    iterations: int = 0  # solver iterations
    ls_iterations: int = 0  # line search iterations
    ccd_iterations: int = 0  # convex collision iterations

    def apply(self, spec: mujoco.MjSpec) -> mujoco.MjSpec:
        """A copy of `spec` with these geometry and physics settings, such as a task's solver settings or cheaper hulls.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> spec = mujoco.MjSpec.from_string(
            ...     '<mujoco><worldbody><body name="d"><freejoint/><geom name="a" size="0.1"/><geom size="0.1"/></body>'
            ...     '<geom name="b" size="0.1" pos="1 0 0"/><geom name="c" size="0.1" pos="0 0 -0.21"/></worldbody>'
            ...     '<contact><pair geom1="a" geom2="b"/><pair geom1="a" geom2="c"/></contact></mujoco>'
            ... )
            >>> near = SceneConfig(qpos_ref=np.array([[0, 0, 0, 1, 0, 0, 0]])).apply(spec)
            >>> near.compile().npair  # only a-c comes near
            1
            >>> pyramidal = mujoco.mjtCone.mjCONE_PYRAMIDAL
            >>> config = SceneConfig(collide="a|c|d", condim=1, condim_geoms="d", timestep=0.01, cone=pyramidal)
            >>> model = config.apply(spec).compile()
            >>> model.geom_contype.tolist(), model.geom_condim.tolist()  # b, c, a, d's unnamed: b no longer collides
            ([0, 1, 1, 1], [3, 3, 3, 1])
            >>> model.opt.timestep, model.opt.cone
            (0.01, 0)
            >>> config = SceneConfig(min_timeconst=0.01, min_impedance_width=0.002)
            >>> model = config.apply(spec).compile()
            >>> model.geom_solref[:, 0].tolist(), model.geom_solimp[:, 2].tolist()  # from 0.02 and 0.001 by default
            ([0.02, 0.02, 0.02, 0.02], [0.002, 0.002, 0.002, 0.002])
            >>> config = SceneConfig(iterations=2, ls_iterations=4, integrator=mujoco.mjtIntegrator.mjINT_EULER)
            >>> opt = config.apply(spec).option
            >>> opt.iterations, opt.ls_iterations, opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
            (2, 4, True)
        """
        spec = spec.copy()
        for mesh in spec.meshes if self.max_hull_vertices > 0 else []:
            mesh.maxhullvert = self.max_hull_vertices
        if self.qpos_ref is not None:
            wide = spec.copy()
            for pair in wide.pairs:
                pair.margin = self.reach
            model, near = wide.compile(), set()
            data = mujoco.MjData(model)
            for q in self.qpos_ref:
                data.qpos[:] = q
                mujoco.mj_kinematics(model, data)
                mujoco.mj_collision(model, data)
                near |= {tuple(sorted(map(int, c.geom))) for c in data.contact[: data.ncon]}
            for pair in list(spec.pairs):
                if tuple(sorted((model.geom(pair.geomname1).id, model.geom(pair.geomname2).id))) not in near:
                    spec.delete(pair)
        for geom in spec.geoms:
            name = geom.name or geom.parent.name
            if self.collide and not re.fullmatch(self.collide, name):
                geom.contype = geom.conaffinity = 0
            elif self.condim and re.fullmatch(self.condim_geoms or ".*", name):
                geom.condim = min(geom.condim, self.condim)
        for pair in spec.pairs if self.condim and not self.condim_geoms else []:
            pair.condim = min(pair.condim, self.condim)
        for element in [*spec.geoms, *spec.pairs, *spec.equalities]:
            if element.solref[0] > 0:  # time constants, not direct stiffness and damping
                element.solref[0] = max(element.solref[0], self.min_timeconst)
            element.solimp[2] = max(element.solimp[2], self.min_impedance_width)
        option = spec.option
        option.timestep = self.timestep or option.timestep
        option.integrator = option.integrator if self.integrator is None else self.integrator
        option.cone = option.cone if self.cone is None else self.cone
        option.impratio = self.impratio or option.impratio
        option.iterations = self.iterations or option.iterations
        option.ls_iterations = self.ls_iterations or option.ls_iterations
        option.ccd_iterations = self.ccd_iterations or option.ccd_iterations
        return spec


class _LegacyBuilder:
    """Expose current element-building calls on MuJoCo 3.2.0 through 3.2.3."""

    def __init__(self, element: Any):
        self._element = element

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._element, name)
        if name == "worldbody":
            return _LegacyBuilder(method)
        if not name.startswith("add_"):
            return method

        def add(*args: Any, **options: Any) -> Any:
            if "default" in options:
                args = (*args, options.pop("default"))
            element = method(*args)
            if name == "add_texture" and "nchannel" in dir(element):
                element.nchannel = 3  # Older spec builders leave the procedural texture's channel count unset.
            for field, value in options.items():
                if field in ("euler", "xyaxes", "zaxis"):
                    orientation = element.alt
                    orientation.type = getattr(mujoco.mjtOrientation, f"mjORIENTATION_{field.upper()}")
                    getattr(orientation, field)[:] = value
                    element.alt = orientation
                    continue
                current = getattr(element, field)
                if isinstance(current, np.ndarray):
                    current[:] = value
                else:
                    setattr(element, field, value)
            if name == "add_numeric":
                element.size = len(options["data"])  # Older spec builders leave the numeric's size unset.
            return _LegacyBuilder(element) if name == "add_body" else element

        return add


def procedural_spec(
    name: str,
    timestep: float,
    *,
    disabled: Tuple[str, ...] = (),
    energy: bool = False,
    rk4: bool = False,
    elliptic: bool = False,
    density: float = 0,
    iterations: int = 100,
    center: Optional[Tuple[float, float, float]] = None,
    extent: Optional[float] = None,
    total_mass: float = 0,
    skybox_last: bool = False,
) -> mujoco.MjSpec:
    """Create a scene spec with the given physics settings and procedural textures."""
    spec = mujoco.MjSpec()
    spec.modelname = name
    version = mujoco.mj_version()
    if version < 325:
        # The earliest spec bindings only expose the options and statistics through the loader.
        root = Element("mujoco", model=name)
        if total_mass:
            SubElement(root, "compiler", settotalmass=str(total_mass))
        option = SubElement(
            root,
            "option",
            timestep=str(timestep),
            density=str(density),
            iterations=str(iterations),
            integrator="RK4" if rk4 else "Euler",
            cone="elliptic" if elliptic else "pyramidal",
        )
        flags = dict.fromkeys(disabled, "disable")
        if energy:
            flags["energy"] = "enable"
        SubElement(option, "flag", flags)
        if center is not None and extent is not None:
            SubElement(root, "statistic", center=" ".join(map(str, center)), extent=str(extent))
        xml = tostring(root, encoding="unicode")
        if version < 324:
            spec.from_string(xml)
            spec = cast(mujoco.MjSpec, _LegacyBuilder(spec))
        else:
            spec = mujoco.MjSpec.from_string(xml)
    else:
        spec.option.timestep = timestep
        spec.option.density = density
        spec.option.iterations = iterations
        if rk4:
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_RK4
        if elliptic:
            spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        for flag in disabled:
            spec.option.disableflags |= getattr(mujoco.mjtDisableBit, f"mjDSBL_{flag.upper()}")
        if energy:
            spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        if center is not None and extent is not None:
            spec.stat.center, spec.stat.extent = center, extent
        if total_mass:
            spec.compiler.settotalmass = total_mass
    skybox: Dict[str, Any] = {
        "name": "skybox",
        "type": mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        "builtin": mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        "rgb1": (0.45, 0.6, 0.78),  # blue overhead, white at the horizon
        "rgb2": (1, 1, 1),
        "width": 800,
        "height": 800,
    }
    tile: Dict[str, Any] = {
        "name": "grid",
        "type": mujoco.mjtTexture.mjTEXTURE_2D,
        "builtin": mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        "rgb1": (0.9, 0.9, 0.9),  # a soft white checker
        "rgb2": (0.8, 0.8, 0.8),
        "width": 300,
        "height": 300,
    }
    for texture in (tile, skybox) if skybox_last else (skybox, tile):
        spec.add_texture(**texture)
    grid = spec.add_material(name="grid", texrepeat=(1, 1), texuniform=True)
    if "mjtTextureRole" in vars(mujoco):
        textures = grid.textures
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        grid.textures = textures
    else:
        grid.texture = "grid"
    for material, rgba in (
        ("self", (0.7, 0.5, 0.3, 1)),
        ("self_default", (0.7, 0.5, 0.3, 1)),
        ("self_highlight", (0, 0.5, 0.3, 1)),
        ("effector", (0.7, 0.4, 0.2, 1)),
        ("effector_default", (0.7, 0.4, 0.2, 1)),
        ("effector_highlight", (0, 0.5, 0.3, 1)),
        ("decoration", (0.3, 0.5, 0.7, 1)),
        ("eye", (0, 0.2, 1, 1)),
        ("target", (0.6, 0.3, 0.3, 1)),
        ("target_default", (0.6, 0.3, 0.3, 1)),
        ("target_highlight", (0.6, 0.3, 0.3, 0.4)),
        ("site", (0.5, 0.5, 0.5, 0.3)),
    ):
        spec.add_material(name=material, rgba=rgba)
    return spec


def compile_with_lighting(spec: mujoco.MjSpec) -> mujoco.MjModel:
    """Compile the scene and set the shared visual options."""
    model = spec.compile()
    model.vis.map.znear = 0.01
    model.vis.quality.shadowsize = 2048
    model.vis.headlight.ambient[:] = (0.62, 0.62, 0.62)  # soft light: light shadows on the white floor
    model.vis.headlight.diffuse[:] = (0.3, 0.3, 0.3)
    model.vis.rgba.haze[:] = (0.88, 0.92, 0.96, 1)
    if model.nlight and model.light_diffuse.sum(0).max() > 0.4:  # more light washes the white floor out
        model.light_diffuse *= 0.4 / model.light_diffuse.sum(0).max()
    model.vis.headlight.specular[:] = (0.1, 0.1, 0.1)
    return model


def motor(
    spec: mujoco.MjSpec,
    name: str,
    target: str,
    *,
    gear: Optional[float] = None,
    limits: Optional[Tuple[float, float]] = None,
    tendon: bool = False,
):
    """Add a direct motor with the scene's default gear and limits unless provided."""
    transmission = mujoco.mjtTrn.mjTRN_TENDON if tendon else mujoco.mjtTrn.mjTRN_JOINT
    actuator = spec.add_actuator(name=name, target=target, trntype=transmission)
    if gear is not None:
        actuator.gear[0] = gear
    if limits is not None:
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.ctrlrange[:] = limits


def main_defaults(spec: mujoco.MjSpec) -> mujoco.MjsDefault:
    """Return the root defaults across MuJoCo's spec bindings."""
    defaults = spec.default
    return defaults() if callable(defaults) else defaults


def joint_dynamics(defaults: mujoco.MjsDefault, *, damping: Optional[float] = None, stiffness: Optional[float] = None):
    """Set scalar joint dynamics in both scalar and polynomial spec bindings."""
    for name, value in (("damping", damping), ("stiffness", stiffness)):
        if value is not None:
            parameter = getattr(defaults.joint, name)
            if isinstance(parameter, float):
                setattr(defaults.joint, name, value)
            else:
                parameter[0] = value


def defer_contacts(geom: mujoco.MjsGeom):
    """Give `geom`'s contacts the other geom's `solref` and `solimp`: `solmix` 0, a lower `priority` from MuJoCo 4.1."""
    if "solmix" in dir(mujoco.MjsGeom):
        geom.solmix = 0.0
    else:  # MuJoCo 4.1 dropped `solmix`: the other geom's friction and condim apply too, not the larger
        geom.priority = -1


def directional_light(body: mujoco.MjsBody, **options: Any):
    """Add a directional light through the available spec binding."""
    if "mjtLightType" in vars(mujoco):
        body.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, **options)
    else:
        body.add_light(directional=True, **options)


CONTACT_DATA = {
    "found": 1,
    "force": 2,
    "torque": 4,
    "dist": 8,
    "pos": 16,
    "normal": 32,
    "tangent": 64,
}  # contact sensor fields
CONTACT_REDUCE = {"none": 0, "mindist": 1, "maxforce": 2, "netforce": 3}  # how a contact sensor combines its matches


def build_contact_sensor(
    spec: mujoco.MjSpec,
    name: str,
    obj: Tuple[int, str],
    ref: Tuple[int, str] = (mujoco.mjtObj.mjOBJ_UNKNOWN, ""),
    data: Sequence[str] = ("found",),
    reduce: str = "none",
    num: int = 1,
) -> mujoco.MjsSensor:
    """Add a contact sensor `name` on `obj` against `ref`, reporting `data` for `num` contacts combined by `reduce`.

    Args:
        spec: The spec to add the sensor to.
        name: The sensor's name.
        obj: `(mujoco.mjtObj, name)`.
        ref: `(mujoco.mjtObj, name)`; without it, contacts with anything count.
        data: Fields to report, keys of `CONTACT_DATA`.
        reduce: How matched contacts combine, a key of `CONTACT_REDUCE`.
        num: Contacts to report.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> spec = build_scene_spec()
        >>> ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 0.1])
        >>> _ = ball.add_geom(name="ball", size=[0.1, 0, 0])
        >>> _ = build_contact_sensor(spec, "touch", (mujoco.mjtObj.mjOBJ_GEOM, "ball"), data=("found", "force"))
        >>> int(spec.compile().sensor_dim[0])
        4
    """
    return spec.add_sensor(
        name=name,
        type=mujoco.mjtSensor.mjSENS_CONTACT,
        objtype=obj[0],
        objname=obj[1],
        reftype=ref[0],
        refname=ref[1],
        intprm=[sum(CONTACT_DATA[field] for field in data), CONTACT_REDUCE[reduce], num],
    )


def _box(body: mujoco.MjsBody, pos: Sequence[float], dims: Sequence[float]):
    """Add a box geom at `pos` with side lengths `dims`, each at least 2e-6 m."""
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=np.maximum(1e-6, np.array(dims) / 2))


def _ring(body: mujoco.MjsBody, center: Sequence[float], size: Sequence[float], hole: Sequence[float], height: float):
    """Add four boxes `height` high framing a `hole` (x, y) at `center` within a `size` (x, y) square."""
    x, y, z = center
    tx = (size[0] - hole[0]) / 2
    ty = (size[1] - hole[1]) / 2
    _box(body, (x, y + (hole[1] + ty) / 2, z), (size[0], ty, height))
    _box(body, (x, y - (hole[1] + ty) / 2, z), (size[0], ty, height))
    _box(body, (x - (hole[0] + tx) / 2, y, z), (tx, hole[1], height))
    _box(body, (x + (hole[0] + tx) / 2, y, z), (tx, hole[1], height))


def build_terrain(
    spec: mujoco.MjSpec,
    kinds: Sequence[str] = ("flat", "stairs", "stairs_inv", "slope", "slope_inv", "random_rough", "wave"),
    rows: int = 10,
    tile: float = 8.0,
    border: float = 20.0,
    seed: int = 0,
) -> np.ndarray:
    """Add a body "terrain" of `tile` m square tiles; return the tiles' spawn origins (rows, len(kinds), 3).

    Args:
        spec: The spec to add the terrain to.
        kinds: A column of tiles per kind.
        rows: Rows of tiles, of difficulty 0 to 1.
        tile: Side of a square tile, m.
        border: Width of the flat ring around the tiles, m.
        seed: Seed of the random_rough heights.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> spec = build_scene_spec(floor=False)
        >>> origins = build_terrain(spec, kinds=("flat", "stairs", "wave"), rows=2)
        >>> origins.shape, spec.compile().nhfield
        ((2, 3, 3), 2)
    """
    body = spec.worldbody.add_body(name="terrain")
    rng = np.random.default_rng(seed)  # random_rough heights
    origins = np.zeros((rows, len(kinds), 3))
    for col, kind in enumerate(kinds):
        for row in range(rows):
            difficulty = row / max(rows - 1, 1)
            cx = -rows * tile / 2 + row * tile + tile / 2
            cy = -len(kinds) * tile / 2 + col * tile + tile / 2
            if kind == "flat":
                _box(body, (cx, cy, -0.5), (tile, tile, 1.0))
                spawn_z = 0.0
            elif kind.startswith("stairs"):  # steps 0 to 0.1 m high, 0.3 m deep, to a 3 m platform; a 1 m flat edge
                rise = 0.1 * difficulty
                run = 0.3
                inner = tile - 2 * 1.0
                steps = max(0, int((inner - 3.0) / (2 * run)))
                top = (steps + 1) * rise
                edge_height = max(rise, 0.05)
                _ring(body, (cx, cy, -edge_height / 2), (tile, tile), (inner, inner), edge_height)
                for k in range(steps):  # step k: a square ring, its top at (k + 1) * rise up or down
                    if kind == "stairs_inv":
                        step_z = -top / 2 - (k + 1) * rise / 2
                        height = top - (k + 1) * rise
                    else:
                        step_z = k * rise / 2
                        height = (k + 2) * rise
                    size = inner - 2 * k * run
                    offset = inner / 2 - (k + 0.5) * run
                    _box(body, (cx, cy + offset, step_z), (size, run, height))
                    _box(body, (cx, cy - offset, step_z), (size, run, height))
                    _box(body, (cx + offset, cy, step_z), (run, size - 2 * run, height))
                    _box(body, (cx - offset, cy, step_z), (run, size - 2 * run, height))
                rest = inner - 2 * steps * run
                if kind == "stairs_inv":
                    _box(body, (cx, cy, -top - rise / 2), (rest, rest, rise))
                    spawn_z = -top
                else:
                    _box(body, (cx, cy, steps * rise / 2), (rest, rest, top + rise))
                    spawn_z = top
            else:  # a heightfield: 0.1 m cells, 0.005 m height units, its outer 2 cells flat
                cells = int(tile / 0.1)
                n = cells - 4  # the cells inside the flat edge
                width = n * 0.1
                unit = 0.005
                i = np.arange(n)
                if kind.startswith("slope"):  # a pyramid of slope 0 to 1, up or down to a 2 m platform
                    slope = -difficulty if kind == "slope_inv" else difficulty
                    peak = int(slope * width / 2 / unit)
                    center = n // 2
                    ramp = (center - np.abs(center - i)) / center
                    raw = peak * ramp[:, None] * ramp[None, :]
                    plateau = raw[center - 10, center - 10]  # the platform's edge, 1 m from the center
                    raw = np.clip(raw, min(0, plateau), max(0, plateau))
                elif kind == "random_rough":  # 0.02 to 0.1 m in 0.02 m steps, a random height per cell
                    raw = rng.choice(np.arange(4, 21, 4), (n, n))
                else:  # wave: 4 waves along x plus 4 along y, 0 to 0.2 m high
                    wavenumber = 2 * np.pi / (n / 4)
                    amplitude = int(0.1 * difficulty / unit)
                    raw = amplitude * (np.cos(i[None, :] * wavenumber) + np.sin(i[:, None] * wavenumber))
                heights = np.zeros((cells, cells), dtype=np.int16)
                heights[2:-2, 2:-2] = np.rint(raw)
                heights = heights.T
                lo = heights.min()
                span = max(heights.max() - lo, 1)
                top = span * unit
                base = top / 4 if kind == "wave" else top  # the depth below the lowest cell
                field = spec.add_hfield(
                    name=f"hfield_{row}_{col}",
                    size=[tile / 2, tile / 2, top, base],
                    nrow=cells,
                    ncol=cells,
                    userdata=((heights - lo) / span).flatten().astype(np.float32).tolist(),
                )
                geom_z = {"slope_inv": -top, "wave": -top / 2}.get(kind, 0.0)  # the flat edge at about z 0
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=field.name, pos=(cx, cy, geom_z))
                spawn_z = {"slope": top, "slope_inv": -top, "random_rough": 0.06, "wave": 0.0}[kind]
            origins[row, col] = cx, cy, spawn_z
    grid = (rows * tile, len(kinds) * tile)
    _ring(body, (0.0, 0.0, -0.5), (grid[0] + 2 * border, grid[1] + 2 * border), grid, 1.0)
    for index, geom in enumerate(body.geoms):
        geom.name = f"terrain_{index}"
    return origins


def build_joint_sim(urdf: str, joint_names: Sequence[str], dt: float, bandwidth: float = 20.0) -> "Sim":
    """A one-world sim of the joints of `urdf` alone, without geometry, gravity or contacts, to try joint moves.

    Args:
        urdf: URDF text.
        joint_names: Joints that each get 10 kg m^2 of armature and a position actuator.
        dt: Time per control step, run in 10 substeps.
        bandwidth: Position actuator bandwidth in rad/s; a move at speed v lags by about 2 v / `bandwidth`.
    """
    from robokit.sim.backend import build_sim

    bare = re.sub(r"<(visual|collision|mujoco)\b.*?</\1>", "", urdf, flags=re.DOTALL)  # joints, inertia only
    spec = mujoco.MjSpec.from_string(bare)
    spec.compiler.boundmass, spec.compiler.boundinertia, spec.compiler.balanceinertia = 1e-3, 1e-6, True
    spec.option.timestep, spec.option.gravity = dt / 10, (0.0, 0.0, 0.0)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    armature = 10.0
    kp, kv = armature * bandwidth**2, 2.0 * armature * bandwidth  # kp (q* - q) - kv q'
    for name in joint_names:
        joint = spec.joint(name)
        joint.armature, joint.actfrclimited = armature, mujoco.mjtLimited.mjLIMITED_FALSE  # no URDF effort cap
        act = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.gaintype, act.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0], act.biasprm[1], act.biasprm[2] = kp, -kp, -kv
    sim = build_sim(spec.compile(), "mjwarp", 1, substeps=10)
    if sim.stream is not None:
        sim.set_torch_stream()  # torch's reads and writes stay ordered with the sim's steps
    return sim


def to_mjcf(
    model: mujoco.MjModel, meshdir: Union[str, Path, None] = None, split_joints: bool = False, pictures: bool = False
) -> str:
    """A compiled model as standalone MJCF (explicit inertials, every object named), as `MjSpec.to_xml` can't save.

    Args:
        model: The compiled model; an unnamed object `i` takes the name `{kind}{i}`, e.g. `body3`.
        meshdir: Meshes go to OBJ files there; None: inline.
        split_joints: A body's joint `k` but its last on a link `{body}__j{k}` (1e-6 kg) above it: same kinematics.
        pictures: For pictures only: flexes and their equalities left out (a renderer draws them), else they raise.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom type="box" size=".1 .2 .3"/>'
        >>> model = mujoco.MjModel.from_xml_string(xml + "</body></worldbody></mujoco>")
        >>> again = mujoco.MjModel.from_xml_string(to_mjcf(model))
        >>> bool(np.allclose(again.body_inertia, model.body_inertia)), again.body(1).name
        (True, 'body1')
    """
    import xml.etree.ElementTree as ET

    m, O = model, mujoco.mjtObj
    if (m.nflex and not pictures) or m.nskin or m.nplugin:
        raise ValueError("to_mjcf: flexes, skins and plugins are not supported")
    s = lambda x: " ".join(f"{float(v):.17g}" for v in np.ravel(x))
    kinds = {O.mjOBJ_BODY: "body", O.mjOBJ_XBODY: "body", O.mjOBJ_JOINT: "joint", O.mjOBJ_GEOM: "geom",
             O.mjOBJ_SITE: "site", O.mjOBJ_CAMERA: "camera", O.mjOBJ_LIGHT: "light", O.mjOBJ_MESH: "mesh",
             O.mjOBJ_HFIELD: "hfield", O.mjOBJ_MATERIAL: "material", O.mjOBJ_TENDON: "tendon",
             O.mjOBJ_ACTUATOR: "actuator", O.mjOBJ_SENSOR: "sensor", O.mjOBJ_EQUALITY: "equality", O.mjOBJ_KEY: "key",
             O.mjOBJ_PAIR: "pair"}  # fmt: skip
    name = lambda t, i: mujoco.mj_id2name(m, t, i) or f"{kinds[t]}{i}"
    root = ET.Element("mujoco", model=m.names[: m.names.index(b"\0")].decode() or "model")
    ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false", autolimits="true", fusestatic="false")
    o = m.opt
    option = ET.SubElement(
        root, "option", timestep=s(o.timestep), gravity=s(o.gravity), wind=s(o.wind), magnetic=s(o.magnetic),
        density=s(o.density), viscosity=s(o.viscosity), impratio=s(o.impratio), tolerance=s(o.tolerance),
        ls_tolerance=s(o.ls_tolerance), noslip_tolerance=s(o.noslip_tolerance), ccd_tolerance=s(o.ccd_tolerance),
        integrator=("Euler", "RK4", "implicit", "implicitfast", "discrete")[o.integrator],
        cone=("pyramidal", "elliptic")[o.cone],
        jacobian=("dense", "sparse", "auto")[o.jacobian], solver=("PGS", "CG", "Newton")[o.solver],
        iterations=str(o.iterations), ls_iterations=str(o.ls_iterations), noslip_iterations=str(o.noslip_iterations),
        ccd_iterations=str(o.ccd_iterations),
    )  # fmt: skip
    flags = {}
    for enum, value in ((mujoco.mjtDisableBit, "disable"), (mujoco.mjtEnableBit, "enable")):
        bits = o.disableflags if value == "disable" else o.enableflags
        for key, bit in enum.__members__.items():
            if key.startswith(("mjDSBL_", "mjENBL_")) and not key.endswith("NDISABLE") and not key.endswith("NENABLE"):
                if bits & int(bit):
                    flags[key[7:].lower()] = value
    if flags:
        ET.SubElement(option, "flag", **flags)

    asset = ET.SubElement(root, "asset")
    for i in range(m.nmesh):
        v, f, graph = m.mesh_vertadr[i], m.mesh_faceadr[i], m.mesh_graphadr[i]
        vert, face = m.mesh_vert[v : v + m.mesh_vertnum[i]], m.mesh_face[f : f + m.mesh_facenum[i]]
        if meshdir is None:
            mesh = ET.SubElement(asset, "mesh", name=name(O.mjOBJ_MESH, i), vertex=s(vert),
                                 face=" ".join(map(str, face.ravel())))  # fmt: skip
        else:
            path = Path(meshdir).resolve() / f"mesh{i}.obj"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "".join(f"v {s(x)}\n" for x in vert) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in face)
            )
            mesh = ET.SubElement(asset, "mesh", name=name(O.mjOBJ_MESH, i), file=str(path))
        if graph >= 0:  # its collision hull, as many vertices as the compiler kept
            mesh.set("maxhullvert", str(max(int(m.mesh_graph[graph]), 4)))
    lift = np.zeros(m.nhfield)  # each height field's lowest point: MJCF elevations are normalized to [0, 1]
    for i in range(m.nhfield):
        a, n, size = m.hfield_adr[i], m.hfield_nrow[i] * m.hfield_ncol[i], m.hfield_size[i].copy()
        data = m.hfield_data[a : a + n].reshape(m.hfield_nrow[i], -1)[::-1]  # MJCF's rows run the other way
        lo, span = float(data.min()), float(data.max() - data.min())
        lift[i], size[2] = lo * size[2], size[2] * span if span > 0 else size[2]
        ET.SubElement(asset, "hfield", name=name(O.mjOBJ_HFIELD, i), nrow=str(m.hfield_nrow[i]),
                      ncol=str(m.hfield_ncol[i]), size=s(size),
                      elevation=s((data - lo) / span if span > 0 else data * 0))  # fmt: skip
    for i in range(m.nmat):
        ET.SubElement(asset, "material", name=name(O.mjOBJ_MATERIAL, i), rgba=s(m.mat_rgba[i]),
                      specular=s(m.mat_specular[i]), shininess=s(m.mat_shininess[i]),
                      reflectance=s(m.mat_reflectance[i]), emission=s(m.mat_emission[i]))  # fmt: skip

    bodies = [ET.SubElement(root, "worldbody")]
    for b in range(1, m.nbody):
        body = ET.SubElement(bodies[m.body_parentid[b]], "body", name=name(O.mjOBJ_BODY, b), pos=s(m.body_pos[b]),
                             quat=s(m.body_quat[b]), gravcomp=s(m.body_gravcomp[b]))  # fmt: skip
        if m.body_mocapid[b] >= 0:
            body.set("mocap", "true")
        ET.SubElement(body, "inertial", pos=s(m.body_ipos[b]), quat=s(m.body_iquat[b]), mass=s(m.body_mass[b]),
                      diaginertia=s(m.body_inertia[b]))  # fmt: skip
        bodies.append(body)
    for j in range(m.njnt):
        body, kind, dof, adr = bodies[m.jnt_bodyid[j]], m.jnt_type[j], m.jnt_dofadr[j], m.jnt_qposadr[j]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            ET.SubElement(body, "joint", name=name(O.mjOBJ_JOINT, j), type="free", damping=s(m.dof_damping[dof]),
                          armature=s(m.dof_armature[dof]), frictionloss=s(m.dof_frictionloss[dof]))  # fmt: skip
            continue
        joint = ET.SubElement(
            body, "joint", name=name(O.mjOBJ_JOINT, j), type=("free", "ball", "slide", "hinge")[kind],
            pos=s(m.jnt_pos[j]), axis=s(m.jnt_axis[j]), limited=str(bool(m.jnt_limited[j])).lower(),
            range=s(m.jnt_range[j]), stiffness=s(m.jnt_stiffness[j]), damping=s(m.dof_damping[dof]),
            armature=s(m.dof_armature[dof]), frictionloss=s(m.dof_frictionloss[dof]), margin=s(m.jnt_margin[j]),
            solreflimit=s(m.jnt_solref[j]), solimplimit=s(m.jnt_solimp[j]), solreffriction=s(m.dof_solref[dof]),
            solimpfriction=s(m.dof_solimp[dof]), actuatorgravcomp=str(bool(m.jnt_actgravcomp[j])).lower(),
            actuatorfrclimited=str(bool(m.jnt_actfrclimited[j])).lower(), actuatorfrcrange=s(m.jnt_actfrcrange[j]),
        )  # fmt: skip
        if kind != mujoco.mjtJoint.mjJNT_BALL:
            joint.set("ref", s(m.qpos0[adr]))
            joint.set("springref", s(m.qpos_spring[adr]))
    for g in range(m.ngeom):
        kind = int(m.geom_type[g])
        geom = ET.SubElement(
            bodies[m.geom_bodyid[g]], "geom", name=name(O.mjOBJ_GEOM, g), type=mujoco.mjtGeom(kind).name[7:].lower(),
            size=s(m.geom_size[g]), pos=s(m.geom_pos[g]), quat=s(m.geom_quat[g]), friction=s(m.geom_friction[g]),
            condim=str(m.geom_condim[g]), contype=str(m.geom_contype[g]), conaffinity=str(m.geom_conaffinity[g]),
            priority=str(m.geom_priority[g]), solref=s(m.geom_solref[g]),
            solimp=s(m.geom_solimp[g]), margin=s(m.geom_margin[g]), gap=s(m.geom_gap[g]), rgba=s(m.geom_rgba[g]),
            group=str(m.geom_group[g]),
        )  # fmt: skip
        if "geom_solmix" in dir(m):  # until MuJoCo 4.1
            geom.set("solmix", s(m.geom_solmix[g]))
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            geom.set("mesh", name(O.mjOBJ_MESH, m.geom_dataid[g]))
        if kind == mujoco.mjtGeom.mjGEOM_HFIELD:
            geom.set("hfield", name(O.mjOBJ_HFIELD, m.geom_dataid[g]))
            up = np.zeros(9)
            mujoco.mju_quat2Mat(up, m.geom_quat[g])
            geom.set("pos", s(m.geom_pos[g] + up.reshape(3, 3)[:, 2] * lift[m.geom_dataid[g]]))
        if m.geom_matid[g] >= 0:
            geom.set("material", name(O.mjOBJ_MATERIAL, m.geom_matid[g]))
    for i in range(m.nsite):
        ET.SubElement(bodies[m.site_bodyid[i]], "site", name=name(O.mjOBJ_SITE, i),
                      type=mujoco.mjtGeom(int(m.site_type[i])).name[7:].lower(), size=s(m.site_size[i]),
                      pos=s(m.site_pos[i]), quat=s(m.site_quat[i]), rgba=s(m.site_rgba[i]), group=str(m.site_group[i]))  # fmt: skip
    for i in range(m.ncam):
        mode = ("fixed", "track", "trackcom", "targetbody", "targetbodycom")[m.cam_mode[i]]
        camera = ET.SubElement(bodies[m.cam_bodyid[i]], "camera", name=name(O.mjOBJ_CAMERA, i), pos=s(m.cam_pos[i]),
                               quat=s(m.cam_quat[i]), fovy=s(m.cam_fovy[i]), mode=mode)  # fmt: skip
        if m.cam_targetbodyid[i] >= 0:
            camera.set("target", name(O.mjOBJ_BODY, m.cam_targetbodyid[i]))
    for i in range(m.nlight):
        ET.SubElement(bodies[m.light_bodyid[i]], "light", name=name(O.mjOBJ_LIGHT, i), pos=s(m.light_pos[i]),
                      dir=s(m.light_dir[i]), type=("spot", "directional", "point", "image")[m.light_type[i]],
                      mode=("fixed", "track", "trackcom", "targetbody", "targetbodycom")[m.light_mode[i]],
                      castshadow=str(bool(m.light_castshadow[i])).lower(), diffuse=s(m.light_diffuse[i]),
                      ambient=s(m.light_ambient[i]), specular=s(m.light_specular[i]),
                      attenuation=s(m.light_attenuation[i]), cutoff=s(m.light_cutoff[i]),
                      exponent=s(m.light_exponent[i]))  # fmt: skip

    contact = ET.SubElement(root, "contact")
    for i in range(m.npair):
        ET.SubElement(contact, "pair", name=name(O.mjOBJ_PAIR, i), geom1=name(O.mjOBJ_GEOM, m.pair_geom1[i]),
                      geom2=name(O.mjOBJ_GEOM, m.pair_geom2[i]), condim=str(m.pair_dim[i]),
                      friction=s(m.pair_friction[i]), solref=s(m.pair_solref[i]),
                      solreffriction=s(m.pair_solreffriction[i]), solimp=s(m.pair_solimp[i]),
                      margin=s(m.pair_margin[i]), gap=s(m.pair_gap[i]))  # fmt: skip
    for signature in m.exclude_signature:
        ET.SubElement(contact, "exclude", body1=name(O.mjOBJ_BODY, int(signature) >> 16),
                      body2=name(O.mjOBJ_BODY, int(signature) & 0xFFFF))  # fmt: skip
    for b in np.flatnonzero(m.body_jntnum > 1) if split_joints else []:  # a link per joint, as MuJoCo chains them
        body, link, joints = bodies[b], bodies[b], bodies[b].findall("joint")
        content = [e for e in body if e.tag != "joint"]
        for e in content + joints[1:]:
            body.remove(e)
        for k, joint in enumerate(joints[1:]):  # each link but the last `{body}__j{k}`: a joint, a negligible mass
            # MuJoCo needs a moving body's mass; its fluid drag acts on a box of sqrt(6 I / m) = 0.2 mm
            ET.SubElement(link, "inertial", pos="0 0 0", mass="1e-6", diaginertia="1e-14 1e-14 1e-14")
            link.set("name", f"{name(O.mjOBJ_BODY, b)}__j{k}")
            link = ET.SubElement(link, "body", name=name(O.mjOBJ_BODY, b))
            link.append(joint)
        link.extend(content)
        link.set("gravcomp", body.attrib.pop("gravcomp"))
        weld, off = m.body_weldid[m.body_parentid[b]], o.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
        for p in np.flatnonzero(m.body_weldid == weld) if weld and not off else []:  # MuJoCo's parent-child filter
            for c in np.flatnonzero(m.body_weldid == b):
                ET.SubElement(contact, "exclude", body1=name(O.mjOBJ_BODY, p), body2=name(O.mjOBJ_BODY, c))

    tendon = ET.SubElement(root, "tendon")
    for i in range(m.ntendon):
        first, wraps = m.tendon_adr[i], range(m.tendon_adr[i], m.tendon_adr[i] + m.tendon_num[i])
        fixed = m.wrap_type[first] == mujoco.mjtWrap.mjWRAP_JOINT
        element = ET.SubElement(
            tendon, "fixed" if fixed else "spatial", name=name(O.mjOBJ_TENDON, i),
            limited=str(bool(m.tendon_limited[i])).lower(), range=s(m.tendon_range[i]),
            stiffness=s(m.tendon_stiffness[i]), damping=s(m.tendon_damping[i]),
            frictionloss=s(m.tendon_frictionloss[i]), springlength=s(m.tendon_lengthspring[i]),
            armature=s(m.tendon_armature[i]), margin=s(m.tendon_margin[i]), solreflimit=s(m.tendon_solref_lim[i]),
            solimplimit=s(m.tendon_solimp_lim[i]),
        )  # fmt: skip
        if not fixed:
            element.set("width", s(m.tendon_width[i]))
            element.set("rgba", s(m.tendon_rgba[i]))
        for w in wraps:
            kind, obj, prm = m.wrap_type[w], int(m.wrap_objid[w]), m.wrap_prm[w]
            if kind == mujoco.mjtWrap.mjWRAP_JOINT:
                ET.SubElement(element, "joint", joint=name(O.mjOBJ_JOINT, obj), coef=s(prm))
            elif kind == mujoco.mjtWrap.mjWRAP_PULLEY:
                ET.SubElement(element, "pulley", divisor=s(prm))
            elif kind == mujoco.mjtWrap.mjWRAP_SITE:
                ET.SubElement(element, "site", site=name(O.mjOBJ_SITE, obj))
            else:  # a sphere or cylinder geom, maybe with a side site
                wrap = ET.SubElement(element, "geom", geom=name(O.mjOBJ_GEOM, obj))
                if prm >= 0:
                    wrap.set("sidesite", name(O.mjOBJ_SITE, int(prm)))

    equality = ET.SubElement(root, "equality")
    for i in range(m.neq):
        kind, a, b, data = m.eq_type[i], int(m.eq_obj1id[i]), int(m.eq_obj2id[i]), m.eq_data[i]
        common = {"name": name(O.mjOBJ_EQUALITY, i), "active": str(bool(m.eq_active0[i])).lower(),
                  "solref": s(m.eq_solref[i]), "solimp": s(m.eq_solimp[i])}  # fmt: skip
        site = m.eq_objtype[i] == O.mjOBJ_SITE
        objs = (lambda t: {f"{t}1": name(getattr(O, f"mjOBJ_{t.upper()}"), a),
                           f"{t}2": name(getattr(O, f"mjOBJ_{t.upper()}"), b)})  # fmt: skip
        if kind == mujoco.mjtEq.mjEQ_CONNECT:
            ET.SubElement(equality, "connect", {**common, **objs("site" if site else "body"),
                                                **({} if site else {"anchor": s(data[:3])})})  # fmt: skip
        elif kind == mujoco.mjtEq.mjEQ_WELD:
            extra = {} if site else {"anchor": s(data[:3]), "relpose": s(data[3:10])}
            ET.SubElement(equality, "weld", {**common, **objs("site" if site else "body"), **extra,
                                             "torquescale": s(data[10])})  # fmt: skip
        elif kind == mujoco.mjtEq.mjEQ_JOINT:
            ET.SubElement(equality, "joint", {**common, "joint1": name(O.mjOBJ_JOINT, a), "polycoef": s(data[:5]),
                                              **({"joint2": name(O.mjOBJ_JOINT, b)} if b >= 0 else {})})  # fmt: skip
        elif kind == mujoco.mjtEq.mjEQ_TENDON:
            ET.SubElement(equality, "tendon", {**common, "tendon1": name(O.mjOBJ_TENDON, a), "polycoef": s(data[:5]),
                                               **({"tendon2": name(O.mjOBJ_TENDON, b)} if b >= 0 else {})})  # fmt: skip
        elif kind != mujoco.mjtEq.mjEQ_FLEX or not pictures:
            raise ValueError(f"to_mjcf: equality type {mujoco.mjtEq(kind).name} is not supported")

    actuator = ET.SubElement(root, "actuator")
    targets = {0: ("joint", O.mjOBJ_JOINT), 1: ("jointinparent", O.mjOBJ_JOINT), 3: ("tendon", O.mjOBJ_TENDON),
               4: ("site", O.mjOBJ_SITE), 5: ("body", O.mjOBJ_BODY)}  # fmt: skip
    for i in range(m.nu):
        trn = int(m.actuator_trntype[i])
        if trn not in targets:
            raise ValueError(f"to_mjcf: actuator transmission {mujoco.mjtTrn(trn).name} is not supported")
        attr, kind = targets[trn]
        general = ET.SubElement(
            actuator, "general", name=name(O.mjOBJ_ACTUATOR, i), gear=s(m.actuator_gear[i]),
            ctrllimited=str(bool(m.actuator_ctrllimited[i])).lower(), ctrlrange=s(m.actuator_ctrlrange[i]),
            forcelimited=str(bool(m.actuator_forcelimited[i])).lower(), forcerange=s(m.actuator_forcerange[i]),
            actlimited=str(bool(m.actuator_actlimited[i])).lower(), actrange=s(m.actuator_actrange[i]),
            dyntype=("none", "integrator", "filter", "filterexact", "muscle", "user")[m.actuator_dyntype[i]],
            gaintype=("fixed", "affine", "muscle", "user")[m.actuator_gaintype[i]],
            biastype=("none", "affine", "muscle", "user")[m.actuator_biastype[i]], dynprm=s(m.actuator_dynprm[i]),
            gainprm=s(m.actuator_gainprm[i]), biasprm=s(m.actuator_biasprm[i]),
            actearly=str(bool(m.actuator_actearly[i])).lower(),
        )  # fmt: skip
        general.set(attr, name(kind, int(m.actuator_trnid[i, 0])))
        if trn == 4 and m.actuator_trnid[i, 1] >= 0:
            general.set("refsite", name(O.mjOBJ_SITE, int(m.actuator_trnid[i, 1])))

    sensor = ET.SubElement(root, "sensor")
    S, owners = mujoco.mjtSensor, {O.mjOBJ_SITE: "site", O.mjOBJ_JOINT: "joint", O.mjOBJ_TENDON: "tendon",
                                   O.mjOBJ_ACTUATOR: "actuator", O.mjOBJ_BODY: "body", O.mjOBJ_XBODY: "body"}  # fmt: skip
    frames = {"FRAMEPOS", "FRAMEQUAT", "FRAMEXAXIS", "FRAMEYAXIS", "FRAMEZAXIS", "FRAMELINVEL", "FRAMEANGVEL",
              "FRAMELINACC", "FRAMEANGACC"}  # fmt: skip
    objtypes = {O.mjOBJ_BODY: "xbody", O.mjOBJ_XBODY: "body", O.mjOBJ_GEOM: "geom", O.mjOBJ_SITE: "site",
                O.mjOBJ_CAMERA: "camera"}  # fmt: skip
    for i in range(m.nsensor):
        kind = S(int(m.sensor_type[i])).name[7:]
        obj, objtype, ref, reftype = (
            int(m.sensor_objid[i]),
            int(m.sensor_objtype[i]),
            int(m.sensor_refid[i]),
            int(m.sensor_reftype[i]),
        )
        attrs = {"name": name(O.mjOBJ_SENSOR, i), "noise": s(m.sensor_noise[i]), "cutoff": s(m.sensor_cutoff[i])}
        if kind in frames:
            attrs.update(objtype=objtypes[objtype], objname=name(objtype, obj))
            if ref >= 0:
                attrs.update(reftype=objtypes[reftype], refname=name(reftype, ref))
        elif kind in ("GEOMDIST", "GEOMNORMAL", "GEOMFROMTO"):
            pair = {O.mjOBJ_GEOM: "geom", O.mjOBJ_BODY: "body"}
            attrs.update({f"{pair[objtype]}1": name(objtype, obj), f"{pair[reftype]}2": name(reftype, ref)})
        elif kind == "CONTACT":
            prm = m.sensor_intprm[i]
            side = lambda t, i, k: {
                O.mjOBJ_GEOM: {f"geom{k}": name(O.mjOBJ_GEOM, i)}, O.mjOBJ_BODY: {f"body{k}": name(O.mjOBJ_BODY, i)},
                O.mjOBJ_XBODY: {f"subtree{k}": name(O.mjOBJ_BODY, i)}, O.mjOBJ_SITE: {"site": name(O.mjOBJ_SITE, i)},
            }[t] if i >= 0 else {}  # fmt: skip
            data = [
                d
                for k, d in enumerate(("found", "force", "torque", "dist", "pos", "normal", "tangent"))
                if prm[0] >> k & 1
            ]
            attrs.update(**side(objtype, obj, 1), **side(reftype, ref, 2), data=" ".join(data),
                         reduce=("none", "mindist", "maxforce", "netforce")[prm[1]], num=str(prm[2]))  # fmt: skip
        elif objtype in owners and obj >= 0:
            attrs[owners[objtype] if kind not in ("SUBTREECOM", "SUBTREELINVEL", "SUBTREEANGMOM") else "body"] = name(
                objtype, obj
            )
        elif kind not in ("CLOCK", "E_KINETIC", "E_POTENTIAL"):
            raise ValueError(f"to_mjcf: sensor {kind} is not supported")
        tag = {"GEOMDIST": "distance", "GEOMNORMAL": "normal", "GEOMFROMTO": "fromto"}.get(
            kind, kind.lower().replace("_", "")
        )
        ET.SubElement(sensor, tag, **attrs)

    keyframe = ET.SubElement(root, "keyframe")
    for i in range(m.nkey):
        ET.SubElement(keyframe, "key", name=name(O.mjOBJ_KEY, i), time=s(m.key_time[i]), qpos=s(m.key_qpos[i]),
                      qvel=s(m.key_qvel[i]), act=s(m.key_act[i]), ctrl=s(m.key_ctrl[i]), mpos=s(m.key_mpos[i]),
                      mquat=s(m.key_mquat[i]))  # fmt: skip
    for parent in list(root):
        if parent.tag in ("contact", "tendon", "equality", "actuator", "sensor", "keyframe", "asset") and not len(
            parent
        ):
            root.remove(parent)
    return ET.tostring(root, encoding="unicode")


def to_usd(
    model: mujoco.MjModel, out: Union[str, Path] = RUNS_DIR / "usd", split_joints: bool = False, pictures: bool = False
) -> str:
    """The model's USD path: `mujoco-usd-converter` (run by `uvx`) on `to_mjcf(model, ...)`, cached."""
    import hashlib
    import shutil
    import subprocess
    import tempfile
    import xml.etree.ElementTree as ET

    key = to_mjcf(model, split_joints=split_joints, pictures=pictures).encode()
    folder = Path(out).resolve() / hashlib.sha1(b"usd3" + key).hexdigest()[:16]
    done = folder / "path.txt"
    if not done.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        final, folder = folder, Path(tempfile.mkdtemp(prefix=folder.name + ".", dir=folder.parent))  # renamed when done
        root = ET.fromstring(to_mjcf(model, folder / "meshes", split_joints, pictures))  # the converter reads meshes
        asset = root.find("asset")
        geoms = {g.get("name"): g for g in root.iter("geom")}
        for g in range(model.ngeom):
            geom = geoms[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"]
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE and not model.geom_size[g][:2].any():
                geom.set("size", " ".join(["500", "500", *geom.get("size", "").split()[2:]]))
            mesh = None  # what the converter has no prim for, as a mesh in the geom's frame: (kind, vertices, faces)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD:  # its grid
                h = model.geom_dataid[g]
                rows, cols, (sx, sy, sz, _) = model.hfield_nrow[h], model.hfield_ncol[h], model.hfield_size[h]
                z = model.hfield_data[model.hfield_adr[h] : model.hfield_adr[h] + rows * cols].reshape(rows, cols) * sz
                y, x = np.meshgrid(np.linspace(-sy, sy, rows), np.linspace(-sx, sx, cols), indexing="ij")
                k = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel() + 1
                faces = np.concatenate(
                    [np.stack([k, k + 1, k + cols + 1], 1), np.stack([k, k + cols + 1, k + cols], 1)]
                )
                mesh = ("hfield", np.stack([x, y, z], -1).reshape(-1, 3), faces)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:  # 11 rings of 24 between its poles
                lat, lon = np.meshgrid(
                    np.linspace(0, np.pi, 13)[1:-1], np.linspace(0, 2 * np.pi, 25)[:-1], indexing="ij"
                )
                ring = np.stack([np.sin(lat) * np.cos(lon), np.sin(lat) * np.sin(lon), np.cos(lat)], -1).reshape(-1, 3)
                k, a = np.arange(24), (2 + 24 * np.arange(10)[:, None] + np.arange(24)).ravel()  # 1-based, as OBJ
                b = 2 + (a - 2) // 24 * 24 + (a - 1) % 24  # the next one around its ring
                faces = np.concatenate([
                    np.stack([np.ones(24, int), 2 + k, 2 + (k + 1) % 24], 1),
                    np.stack([a, a + 24, b], 1), np.stack([b, a + 24, b + 24], 1),
                    np.stack([242 + k, np.full(24, 266), 242 + (k + 1) % 24], 1),
                ])  # fmt: skip
                mesh = ("ellipsoid", np.concatenate([[[0, 0, 1]], ring, [[0, 0, -1]]]) * model.geom_size[g], faces)
            if mesh is not None:
                kind, vertices, faces = mesh
                path = folder / "meshes" / f"{kind}{g}.obj"
                path.parent.mkdir(exist_ok=True)
                path.write_text("".join(f"v {a} {b} {c}\n" for a, b, c in vertices)
                                + "".join(f"f {a} {b} {c}\n" for a, b, c in faces))  # fmt: skip
                asset = ET.SubElement(root, "asset") if asset is None else asset  # a scene of primitives has none
                ET.SubElement(asset, "mesh", name=f"{kind}_mesh{g}", file=str(path))
                for key in ("hfield", "size"):
                    geom.attrib.pop(key, None)
                geom.set("type", "mesh")
                geom.set("mesh", f"{kind}_mesh{g}")
        (folder / "model.xml").write_text(ET.tostring(root, encoding="unicode"))
        # its own environment: the converter needs MuJoCo 4 and usd-exchange, which clash with Newton's MuJoCo and pxr
        uvx = shutil.which("uvx") or str(Path.home() / ".local/bin/uvx")  # uv's default install, often off PATH
        pins = ["--with", "tinyobjloader==2.0.0rc13"]  # its 2.0.0 dropped `ObjReader`, which the converter calls
        command = [uvx, "--python", "3.12", *pins, "--from", "mujoco-usd-converter==0.10.0", "mujoco_usd_converter"]
        subprocess.run([*command, str(folder / "model.xml"), str(folder / "usd")], check=True, capture_output=True)
        (folder / "path.txt").write_text(next((folder / "usd").glob("*.usda")).name)
        if final.exists() and not done.exists():  # an older version's unfinished one
            shutil.rmtree(final, ignore_errors=True)
        try:  # whole, so another process never reads a half-written one
            folder.rename(final)
        except OSError:  # another process finished it first
            shutil.rmtree(folder)
        folder = final
    return str(folder / "usd" / done.read_text())  # an absolute path from an older cache stays as is
