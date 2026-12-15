# pyright: reportArgumentType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportMissingImports=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportCallIssue=false
"""`Sim`: the worlds every backend steps, of one model or several scenes, as MuJoCo Warp's model and data."""

import copy
import dataclasses
import gc
import hashlib
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from functools import cached_property
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import mujoco
import numpy as np
import warp as wp

from robokit.utils.warp_utils import wp_vec7


if TYPE_CHECKING:
    from robokit.sim.entity import Entity
    from robokit.sim.sensor import ContactSensor


try:
    import mujoco_warp as mjw
except ModuleNotFoundError as error:
    if error.name != "mujoco_warp":
        raise
    mjw = None
else:
    from mujoco_warp._src import math as mjmath


# --- fields ----------------------------------------------------------------
_STATE = ("qpos", "qvel", "act", "ctrl", "qacc_warmstart", "time")  # the data fields `reset` restores
# The model fields `mjw.set_const` derives from masses and inertias; randomized masses need them per world too.
_DERIVED = (
    "body_subtreemass",
    "dof_invweight0",
    "body_invweight0",
    "tendon_length0",
    "tendon_invweight0",
    "actuator_acc0",
)
# The model fields with a world axis; the others are shared by every world.
_BATCHED = (
    {f.name for f in dataclasses.fields(mjw.Model) if getattr(f.type, "shape", ())[:1] == ("*",)}
    if mjw is not None
    else set()
)
# The mesh fields `set_scenes` copies from a merge (as `mjw.put_model` would, without its per-call checks), by size.
_MESHES = (
    {
        size: [f.name for f in dataclasses.fields(mjw.Model) if getattr(f.type, "shape", ("",))[0] == size]
        for size in (
            "nmesh",
            "nmeshvert",
            "nmeshnormal",
            "nmeshface",
            "nmeshgraph",
            "nmeshpoly",
            "nmeshpolyvert",
            "nmeshpolymap",
        )
    }
    if mjw is not None
    else {}
)


def _initial_data(model: mujoco.MjModel, data: Any, key: Optional[str]) -> mujoco.MjData:
    """`data` if a `mujoco.MjData`, else keyframe `key`'s state (else the defaults), `data`'s fields set, forwarded."""
    if isinstance(data, mujoco.MjData):
        return data
    out = mujoco.MjData(model)
    if key is not None:
        mujoco.mj_resetDataKeyframe(model, out, model.key(key).id)
    for name, value in (data or {}).items():
        if np.ndim(getattr(out, name)) == 0:  # `time`
            setattr(out, name, float(value))
        else:
            getattr(out, name)[:] = np.reshape(value, getattr(out, name).shape)
    mujoco.mj_forward(model, out)
    return out


class _Graphs(dict):
    """A simulator's captured CUDA graphs by name; `revision` counts their drops."""

    revision = 0

    def drop(self):
        """Forget the graphs, which read replaced arrays."""
        self.clear()
        self.revision += 1


class _Fields:
    """Cached Warp arrays of the fields of a `mjw.Data`, `mjw.Model` or `mjw.Option`; no reference to the `Sim`."""

    def __init__(self, struct: Any, nworld: int, graphs: _Graphs):
        self.__dict__.update(_struct=struct, _nworld=nworld, _graphs=graphs)  # past `__setattr__`

    def __getattr__(self, field: str) -> Any:
        """The field; a model field with a world axis gets a row per world on first access."""
        value, nworld = getattr(self._struct, field), self._nworld
        if field in _BATCHED and value.shape[0] < nworld:  # copy the shared row(s) out to every world
            value = wp.array(value.numpy()[np.arange(nworld) % value.shape[0]], dtype=value.dtype, device=value.device)
            setattr(self, field, value)
        self.__dict__[field] = value
        return value

    def __setattr__(self, field: str, value: Any):
        """Replace the field and drop the simulator's graphs, which hold the old array."""
        setattr(self._struct, field, value)
        self.__dict__[field] = value
        self.__dict__.pop("_torch", None)  # its torch views hold the old
        self._graphs.drop()


class _TorchData(types.SimpleNamespace):
    """Torch views of simulator arrays, with derived matrices for quaternions kept by newer engines."""

    def __getattr__(self, field: str) -> Any:
        if field.endswith("mat"):
            q_wxyz = vars(self).get(f"{field[:-3]}quat")
            if q_wxyz is not None:
                from robokit.xform.warp.torch_wrappers import quaternion_to_matrix

                return quaternion_to_matrix(q_wxyz)
        raise AttributeError(field)


class _DataFields(_Fields):
    """`_Fields` of a `mjw.Data` plus `substep_sensordata` and cached Torch views."""

    @property
    def torch(self) -> types.SimpleNamespace:
        if "_torch" not in self.__dict__:
            views = {}
            for name, value in vars(self._struct).items():  # its fields, and `Sim`'s quaternions before MuJoCo Warp 4.1
                if isinstance(value, wp.array):
                    views[name] = wp.to_torch(value)
            views["substep_sensordata"] = wp.to_torch(self.substep_sensordata)
            self.__dict__["_torch"] = _TorchData(**views)
        return self.__dict__["_torch"]


# m: a geom's or pair's margin in the worlds whose scene lacks it: it never collides there, but rays and renders see it.
_NO_CONTACT_MARGIN = -1e3


# --- simulator -------------------------------------------------------------
@wp.kernel
def _mask_kernel(mask: wp.array(dtype=Any), out: wp.array(dtype=int)):
    w = wp.tid()
    out[w] = 0
    if mask[w]:
        out[w] = 1


@wp.kernel
def _reset_kernel(mask: wp.array(dtype=int), value: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    if mask[w]:
        out[w, i] = value[w, i]


@wp.kernel
def _scene_kernel(
    mask: wp.array(dtype=int), scene: wp.array(dtype=int), rows: wp.array2d(dtype=Any), out: wp.array2d(dtype=Any)
):
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    if mask[w]:
        out[w, i] = rows[scene[w], i]


@wp.kernel
def _contact_mask_kernel(world: wp.array(dtype=int), count: wp.array(dtype=int), hit: wp.array(dtype=int)):
    i = wp.tid()
    if i < count[0]:
        wp.atomic_max(hit, world[i], 1)


@wp.kernel
def _body_kernel(
    xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), T_world_body: wp.array2d(dtype=wp_vec7)
):
    w, b = wp.tid()  # pyright: ignore[reportAssignmentType]
    p, q = xpos[w, b], xquat[w, b]  # MuJoCo's quaternion: w first
    T_world_body[w, b] = wp_vec7(p[0], p[1], p[2], q[0], q[1], q[2], q[3])


@wp.kernel
def _static_kernel(
    mask: wp.array(dtype=int),
    geoms: wp.array(dtype=int),
    geom_bodyid: wp.array(dtype=int),
    geom_pos: wp.array2d(dtype=wp.vec3),
    geom_quat: wp.array2d(dtype=wp.quat),
    xpos: wp.array2d(dtype=wp.vec3),
    xquat: wp.array2d(dtype=wp.quat),
    geom_xpos: wp.array2d(dtype=wp.vec3),
    geom_xquat: wp.array2d(dtype=wp.quat),
    geom_xmat: wp.array2d(dtype=wp.mat33),  # None from MuJoCo Warp 4.1
):
    # MuJoCo Warp places the geoms of static bodies once, in `put_data`; kinematics still computes the bodies' frames
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    g = geoms[i]
    b = geom_bodyid[g]
    if mask[w]:
        q = mjmath.mul_quat(xquat[w, b], geom_quat[w % geom_quat.shape[0], g])
        geom_xpos[w, g] = xpos[w, b] + mjmath.rot_vec_quat(geom_pos[w % geom_pos.shape[0], g], xquat[w, b])
        geom_xquat[w, g] = q
        if geom_xmat.shape[0] > 0:
            geom_xmat[w, g] = mjmath.quat_to_mat(q)


@wp.kernel
def _xquat_kernel(
    xquat: wp.array2d(dtype=wp.quat),
    geom_bodyid: wp.array(dtype=int),
    geom_quat: wp.array2d(dtype=wp.quat),
    site_bodyid: wp.array(dtype=int),
    site_quat: wp.array2d(dtype=wp.quat),
    geom_xquat: wp.array2d(dtype=wp.quat),
    site_xquat: wp.array2d(dtype=wp.quat),
):
    # MuJoCo Warp 4.1's geom and site frames, for older releases, which keep only their matrices
    w, i = wp.tid()  # pyright: ignore[reportAssignmentType]
    if i < geom_xquat.shape[1]:
        geom_xquat[w, i] = mjmath.mul_quat(xquat[w, geom_bodyid[i]], geom_quat[w % geom_quat.shape[0], i])
    if i < site_xquat.shape[1]:
        site_xquat[w, i] = mjmath.mul_quat(xquat[w, site_bodyid[i]], site_quat[w % site_quat.shape[0], i])


@wp.kernel
def _pair_keys(
    ncollision: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    world: wp.array(dtype=int),
    ngeom: int,
    nworld: int,
    keys: wp.array(dtype=int),
    index: wp.array(dtype=int),
):
    i = wp.tid()
    index[i] = i
    keys[i] = wp.where(i < ncollision[0], (pair[i][0] * ngeom + pair[i][1]) * nworld + world[i], 2147483647)


@wp.kernel
def _pair_gather(
    ncollision: wp.array(dtype=int),
    index: wp.array(dtype=int),
    pair_in: wp.array(dtype=wp.vec2i),
    pairid_in: wp.array(dtype=wp.vec2i),
    world_in: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    pairid: wp.array(dtype=wp.vec2i),
    world: wp.array(dtype=int),
):
    i = wp.tid()
    if i < ncollision[0]:
        j = index[i]
        pair[i] = pair_in[j]
        pairid[i] = pairid_in[j]
        world[i] = world_in[j]


def _by_pair(narrowphase: Callable) -> Callable:
    """MuJoCo Warp's `narrowphase` on its candidates sorted by geom pair, then world: each GPU warp runs one pair."""

    def narrowphase_by_pair(m: Any, d: Any, ctx: Any):
        if Sim._pair_sort_model.get() is not m:
            narrowphase(m, d, ctx)
            return
        n, pair, pairid, world = d.naconmax, ctx.collision_pair, ctx.collision_pairid, ctx.collision_worldid
        keys, index = wp.empty(2 * n, dtype=int), wp.empty(2 * n, dtype=int)
        wp.launch(_pair_keys, dim=n, inputs=[d.ncollision, pair, world, m.ngeom, d.nworld], outputs=[keys, index])
        wp.utils.radix_sort_pairs(keys, index, n)
        inputs = [d.ncollision, index, wp.clone(pair), wp.clone(pairid), wp.clone(world)]
        wp.launch(_pair_gather, dim=n, inputs=inputs, outputs=[pair, pairid, world])
        narrowphase(m, d, ctx)

    return narrowphase_by_pair


class Sim:
    """`nworld` worlds of `model`, or `nworld[i]` of each scene `model[i]`, which a backend (`build_sim`) steps.

    Args:
        model: A `mujoco.MjModel` or `mujoco.MjSpec`, or `MjSpec` scenes that may differ in geoms, meshes, inertias, ...
        nworld: The worlds, or each scene's; each world gets its scene's values.
        data: The state `reset()` restores (an `MjData`, or fields by name over `key`'s); several scenes take neither.
        device: The Warp device; on a GPU each call runs as one cached CUDA graph.
        nccdmax: Convex-collision contacts per world (a pool, as `nconmax`); fewer saves most of a mesh scene's memory.
        dt: The control step (s), a multiple of the timestep, in place of `substeps`.
        step_refresh: Refresh these fields by default after stepping: True for sensors, "kinematics" for poses.
        compact_contacts: Size the buffers from the model when contacts cannot occur.
        sort_pairs: Sort the narrowphase's candidates by geom pair: faster for many worlds of few mesh pairs (pen spin).

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import mujoco, numpy as np, warp as wp
        >>> from robokit.sim import build_sim
        >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
        >>> xml += '<body pos="0 0 .5"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 8, substeps=4)
        >>> sim.model.geom_friction.shape  # one row per world, ready to randomize
        (8, 2)
        >>> sim.opt.iterations = 5  # from the next step on
        >>> sim.step()
        >>> bool((sim.data.qpos.numpy()[:, 2] < 0.5).all()), sim.data.substep_sensordata.shape
        (True, (4, 8, 0))
        >>> by_pair = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 8, substeps=4, sort_pairs=True)
        >>> by_pair.opt.iterations = 5
        >>> by_pair.step()  # the same contacts, found in another order
        >>> bool(np.allclose(by_pair.data.qpos.numpy(), sim.data.qpos.numpy()))
        True
        >>> sim.reset(wp.array(np.arange(8) < 4))  # the first four worlds back to the start
        >>> z = sim.data.qpos.numpy()[:, 2]
        >>> float(z[0]), bool(z[7] < 0.5)
        (0.5, True)
        >>> big = mujoco.MjSpec.from_string(xml.replace('size=".1"', 'size=".2"'))
        >>> mixed = build_sim([mujoco.MjSpec.from_string(xml), big], "mjwarp", [3, 5])  # worlds 3 to 7: the big ball
        >>> (mixed.model.geom_size.numpy()[:, 1, 0] > 0.15).tolist()
        [False, False, False, True, True, True, True, True]
        >>> pos = mixed.model.geom_pos.numpy()
        >>> pos[0, 0, 2] = -1.0  # world 0's floor, a static geom, a meter lower ...
        >>> mixed.model.geom_pos.assign(pos)
        >>> mixed.reset(wp.array(np.arange(8) == 0))  # ... from its next reset
        >>> mixed.data.geom_xpos.numpy()[:2, 0, 2].tolist()
        [-1.0, 0.0]
    """

    physics: str = "mjwarp"
    """Name of the physics engine that advances these worlds."""

    mjm: mujoco.MjModel
    """The `mujoco.MjModel` whose layout `data` follows: bodies, joints, sensors (for several scenes, their merge)."""
    nworld: int
    """The worlds, the leading axis of every `data` field."""
    substeps: int
    """Physics steps of `mjm.opt.timestep` per `step()`."""
    stream: Optional[wp.Stream]
    """The CUDA stream it launches on (None on the CPU); other GPU work on it stays ordered without host syncs."""
    data: Any
    """Warp arrays named and laid out as in `mujoco.MjData`, a leading world axis `(nworld, ...)`; `torch`: views."""
    model: Any
    """`mujoco.MjModel`'s fields, a row per world copied from the shared row on first use; an assigned array stays."""
    opt: Any
    """`model`'s options (`mujoco.MjOption`'s fields), read from the next call on."""
    deformable: Any = None
    """State for coupled particles or rods when the scene declares them."""
    model_is_live: bool = False
    """Whether the worlds use `mjm` directly, so changes to its arrays take effect immediately."""
    rng: Optional[np.random.Generator] = None
    """`randomize`'s generator, seeded at its first draw from `torch.manual_seed`'s seed, or by `reseed`."""

    _merged: ClassVar[
        Dict[Tuple[int, ...], Tuple[List[mujoco.MjSpec], Any]]
    ] = {}  # the last scene lists merged, by their specs' ids, reused by later sims
    _merged_lock = threading.Lock()
    _summaries: ClassVar[Dict[int, Tuple[mujoco.MjSpec, Dict[str, Any]]]] = {}  # the last 512 specs merged, by id
    _pair_sort_model: ClassVar[ContextVar[Any]] = ContextVar("pair_sort_model", default=None)
    _pair_sort_lock = threading.Lock()
    _pair_narrowphase: ClassVar[Optional[Callable]] = None

    def __init__(
        self,
        model: Union[mujoco.MjModel, mujoco.MjSpec, Sequence[mujoco.MjSpec]],
        nworld: Union[int, Sequence[int]],
        data: Optional[Union[mujoco.MjData, Mapping[str, Any]]] = None,
        substeps: int = 1,
        njmax: Optional[int] = None,
        nconmax: Optional[int] = None,
        key: Optional[str] = None,
        device=None,
        nccdmax: Optional[int] = None,
        dt: Optional[float] = None,
        sort_pairs: bool = False,
        step_refresh: Union[bool, Literal["kinematics"]] = False,
        compact_contacts: bool = False,
    ):
        self._args = {k: v for k, v in locals().items() if k not in ("self", "nworld")}  # for `resized`
        model = model.compile() if isinstance(model, mujoco.MjSpec) else model  # one scene's spec: its model
        mixed = not isinstance(model, mujoco.MjModel)
        scenes = model
        if mixed:  # one merge per list of scenes: simulators of the same scenes, `resized` ones too, reuse it
            if data is not None or key is not None:
                raise ValueError("several scenes start from their own defaults: no data or key")
            model, _, initial, _ = self.merge_scenes(scenes)  # each scene's initial state
        else:
            data = _initial_data(model, data, key)
            initial = [{f: np.atleast_1d(getattr(data, f)) for f in _STATE}]
        if dt is not None:
            substeps = round(dt / model.opt.timestep)
            if abs(substeps * model.opt.timestep - dt) > 1e-9:
                raise ValueError(f"the control step {dt} s is not a multiple of the timestep {model.opt.timestep} s")
        self._counts = np.broadcast_to(nworld, len(initial))  # each scene's worlds
        scene = np.repeat(np.arange(len(initial)), self._counts)  # each world's scene
        self.mjm, self.nworld, self.substeps, self.device = model, len(scene), substeps, wp.get_device(device)
        self.sort_pairs = sort_pairs
        self.step_refresh: Union[bool, Literal["kinematics"]] = step_refresh
        self._reset_scratch: Optional[Sim] = None
        self._contact_mask: Optional[wp.array] = None
        self._sensor_slices: Dict[str, slice] = {}
        if compact_contacts:
            flags = model.opt.disableflags
            unconstrained = bool(flags & mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
            no_contacts = unconstrained or bool(flags & mujoco.mjtDisableBit.mjDSBL_CONTACT)
            if nconmax is None and no_contacts:
                nconmax = 0
            if njmax is None:
                if unconstrained:
                    njmax = 0
                elif no_contacts and not model.neq and not model.nflex:
                    njmax = int(model.jnt_limited.sum() + model.tendon_limited.sum()) + int(
                        (model.dof_frictionloss > 0).sum() + (model.tendon_frictionloss > 0).sum()
                    )
                if njmax == 0 and model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4:
                    njmax = 1  # Implicit damping still uses the solver's Ma.
        self.stream = wp.get_stream(self.device) if self.device.is_cuda else None
        self._graphs = _Graphs()  # also how often arrays they read were replaced: graphs that record these go stale
        self._ray_scene: Optional[Any] = None  # `cast_rays`' geoms
        with wp.ScopedDevice(self.device):
            self._m = mjw.put_model(model)
            if hasattr(mjw, "OverflowType"):  # newer MuJoCo Warp prints every world's overflows; caps are on purpose
                self._m.opt.warn_overflow = 0
            weight = model.body_invweight0.reshape(-1, 2).copy()
            turning = (weight[:, 0] == 0) & (
                weight[:, 1] > 0
            )  # only turns about its origin: contacts' R would be 1e-15
            if turning.any():  # which float32 solvers turn into NaN: the weight at its geoms' reach instead
                reach = np.zeros(model.nbody)
                np.maximum.at(reach, model.geom_bodyid, np.linalg.norm(model.geom_pos, axis=1) + model.geom_rbound)
                weight[turning, 0] = weight[turning, 1] * reach[turning] ** 2
                self._m.body_invweight0 = wp.array(weight[None], dtype=wp.vec2)
            contact = model.sensor_type == mujoco.mjtSensor.mjSENS_CONTACT
            if not np.isin(model.sensor_intprm[contact, 1], (1, 2)).any():  # no contact sensor sorts its matches:
                self._m.block_dim.contact_sort = 1  # the sort's launch, a block per world and sensor, returns at once
            sizes = {"nworld": self.nworld, "nconmax": nconmax, "njmax": njmax, "nccdmax": nccdmax}
            over = not mixed and (
                (nconmax is not None and data.ncon > nconmax) or (njmax is not None and data.nefc > njmax)
            )
            if over:  # more contacts than the buffers hold, as stepping caps them: the next forward's, not the start's
                data = copy.copy(data)
                data.ncon = data.nefc = 0
            # several scenes start from their defaults, which `reset` writes below: no host copy of every world's data
            self._d = mjw.make_data(model, **sizes) if mixed else mjw.put_data(model, data, **sizes)
            self._matrices = "geom_xquat" not in vars(self._d)  # MuJoCo Warp before 4.1 keeps only rotation matrices
            if self._matrices:  # so 4.1's geom and site quaternions, which `_launch` fills after every launch
                self._d.geom_xquat = wp.zeros((self.nworld, model.ngeom), dtype=wp.quat)
                self._d.site_xquat = wp.zeros((self.nworld, model.nsite), dtype=wp.quat)
            if (
                self._d.naconmax == 0
                and self._m.opt.disableflags & (mjw.DisableBit.CONTACT | mjw.DisableBit.CONSTRAINT)
                and not self._m.opt.enableflags & mjw.EnableBit.SLEEP
            ):
                self._m.opt.run_collision_detection = False  # the empty contact buffer starts with a zero count
            self.data, self.model, self.opt = (
                _DataFields(self._d, self.nworld, self._graphs),
                _Fields(self._m, self.nworld, self._graphs),
                _Fields(self._m.opt, self.nworld, self._graphs),  # a change takes effect from the next call
            )
            sensordata = wp.zeros((substeps, self.nworld, model.nsensordata), dtype=float)
            self.data.__dict__["substep_sensordata"] = sensordata  # not a `mjw.Data` field
            self._mask = wp.zeros(self.nworld, dtype=int)  # `reset`'s, at a fixed address its cached graph reads
            self._static = wp.array(np.flatnonzero(model.body_weldid[model.geom_bodyid] == 0), dtype=int)
            self._scene = wp.array(scene, dtype=int)
            self._scene_rows: List[Tuple[wp.array, wp.array]] = []  # for `set_scene`: each world's field, every scene's
            self._initial: List[Tuple[wp.array, wp.array]] = []  # for `reset`: each `_STATE` field, its initial rows
            for f in _STATE:
                value = np.stack([d[f] for d in initial])[scene]  # its starting scene's
                self._initial.append((getattr(self._d, f).reshape((self.nworld, -1)), wp.array(value, dtype=float)))
        if mixed:  # the scenes' meshes, values and initial states
            self.set_scenes(scenes)
            self._graphs.revision = 0  # no graph read the arrays it replaced
            with wp.ScopedDevice(self.device):
                mjw.forward(self._m, self._d)  # no graph: a large simulator's may not fit beside its step's
        if self._matrices:  # the initial frames' quaternions
            self._launch(None, lambda: None)

    @property
    def graph_revision(self) -> int:
        """How often arrays the graphs read were replaced: graphs that record these go stale."""
        return self._graphs.revision

    def resized(self, nworld: int) -> "Sim":
        """A new simulator of this one's scenes and settings with `nworld` worlds, each scene's in proportion."""
        if isinstance(self._args["model"], mujoco.MjModel):
            return type(self)(nworld=nworld, **self._args)
        if np.any(self._counts * nworld % self.nworld):
            raise ValueError(f"{nworld} worlds don't split over the scenes in proportion to {self._counts.tolist()}")
        return type(self)(nworld=list(self._counts * nworld // self.nworld), **self._args)

    def set_const(self):
        """Recompute constants derived from masses and inertias, per world, after randomizing them or `body_ipos`."""
        for field in _DERIVED:
            getattr(self.model, field)
        with wp.ScopedDevice(self.device):
            mjw.set_const(self._m, self._d)

    def build_entity(self, prefix: str, soft_joint_pos_limit_factor: float = 1.0) -> "Entity":
        """The `robokit.sim.Entity` named `prefix*`, its default pose the initial `qpos`.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body name="r/base" pos="0 0 .5"><freejoint name="r/root"/><geom size=".1"/>'
            >>> xml += '<body><joint name="r/a"/><geom size=".1"/></body></body></worldbody></mujoco>'
            >>> robot = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2).build_entity("r/")
            >>> robot.joint_names, robot.data.default_root_state[:3].tolist()
            (['a'], [0.0, 0.0, 0.5])
        """
        from robokit.sim.entity import Entity

        default_qpos = self._initial[0][1].numpy()[0]  # `qpos`, world 0's
        return Entity(self, prefix, default_qpos, soft_joint_pos_limit_factor)

    def build_contact_sensor(self, name: str, track_air_time: bool = False) -> "ContactSensor":
        """A `robokit.sim.ContactSensor` of the contact sensors named `{name}_{primary}_{found or force}`.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body><freejoint/><geom name="ball" size=".1"/></body></worldbody><sensor>'
            >>> xml += '<contact name="touch_ball_found" geom1="ball" data="found"/></sensor></mujoco>'
            >>> build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2).build_contact_sensor("touch").primary_names
            ['ball']
        """
        from robokit.sim.sensor import ContactSensor

        return ContactSensor(self, name, track_air_time)

    @cached_property
    def parts(self) -> Dict[Tuple[Any, ...], Any]:
        """The entities and contact sensors `entity` and `contact` built so far, by kind, name and options."""
        return {}

    def entity(self, name: str, soft_joint_pos_limit_factor: float = 1.0) -> "Entity":
        """The `Entity` of the names under `name/` (else those starting with `name`), built once.

        Args:
            name: The entity's MJCF prefix, without its `/`.
            soft_joint_pos_limit_factor: Its soft joint limits' share of the range; all factors share one encoder bias.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body name="r/base"><freejoint/><geom size=".1"/></body></worldbody>'
            >>> xml += '<custom><text name="r/tag" data="red"/></custom></mujoco>'
            >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2)
            >>> sim.entity("r") is sim.entity("r"), sim.entity("r").body_names, sim.text("r/tag")
            (True, ['base'], 'red')
        """
        parts, key = self.parts, ("entity", name, soft_joint_pos_limit_factor)
        if key not in parts:
            mjm = self.mjm
            names = [mjm.body(i).name for i in range(mjm.nbody)] + [mjm.joint(i).name for i in range(mjm.njnt)]
            prefix = f"{name}/" if any(n.startswith(f"{name}/") for n in names) else name
            entity = parts[key] = self.build_entity(prefix, soft_joint_pos_limit_factor)
            if soft_joint_pos_limit_factor != 1.0:
                entity.data.encoder_bias = self.entity(name).data.encoder_bias
        return parts[key]

    def contact(self, name: str) -> "ContactSensor":
        """The `ContactSensor` of the sensors named `{name}_{primary}_{found or force}`, built once."""
        parts, key = self.parts, ("contact", name)
        if key not in parts:
            parts[key] = self.build_contact_sensor(name)
        return parts[key]

    def text(self, name: str) -> str:
        """The model's custom text `name` (`MjSpec.add_text`), e.g. a data file the task's components read."""
        mjm = self.mjm
        k = [mjm.names[a:].split(b"\0", 1)[0].decode() for a in mjm.name_textadr].index(name)
        return mjm.text_data[mjm.text_adr[k] : mjm.text_adr[k] + mjm.text_size[k] - 1].decode()

    def get_sensor(self, name: str) -> Any:
        """(nworld, dim): sensor `name`'s readings, a zero-copy torch view of `data.sensordata`.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body name="b" pos="0 0 .5"><freejoint/><geom size=".1"/></body></worldbody>'
            >>> xml += '<sensor><framepos name="p" objtype="body" objname="b"/></sensor></mujoco>'
            >>> build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2).get_sensor("p").tolist()
            [[0.0, 0.0, 0.5], [0.0, 0.0, 0.5]]
        """
        if name not in self._sensor_slices:
            sensor = self.mjm.sensor(name)
            adr = int(self.mjm.sensor_adr[sensor.id])
            self._sensor_slices[name] = slice(adr, adr + int(self.mjm.sensor_dim[sensor.id]))
        return self.data.torch.sensordata[:, self._sensor_slices[name]]

    def state(self, world: int = 0) -> Dict[str, np.ndarray]:
        """World `world`'s `qpos`, `qvel`, `act`, `ctrl`, `qacc_warmstart` and `time`: a start for `build_sim`'s `data`.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
            >>> model = mujoco.MjModel.from_xml_string(
            ...     xml + '<body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
            ... )
            >>> probe = build_sim(model, "mjwarp", 1, data={"qpos": [0, 0, 0.5, 1, 0, 0, 0]}, device="cpu")
            >>> for _ in range(500):  # 1 s: the ball falls onto the plane and settles
            ...     probe.step()
            >>> sim = build_sim(model, "mjwarp", 4, data=probe.state(), device="cpu")  # every world starts at rest
            >>> sim.reset(wp.ones(4, dtype=int))
            >>> bool(np.allclose(sim.data.qpos.numpy()[:, 2], 0.1, atol=1e-3))
            True
        """
        return {f: np.array(getattr(self.data, f).numpy()[world]) for f in _STATE}

    def _mjdata(self, world: int) -> mujoco.MjData:
        """World `world`'s state in a `mujoco.MjData`, forwarded on the CPU, for the geometric queries below."""
        fields = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")
        return _initial_data(self.mjm, {f: getattr(self.data, f).numpy()[world] for f in fields}, None)

    def contacts(self, world: int = 0) -> Dict[str, np.ndarray]:
        """World `world`'s contacts (`cpu_state`: at its last `forward()`): `geom`, `dist`, `pos`, `normal`, `force`.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
            >>> model = mujoco.MjModel.from_xml_string(
            ...     xml + '<body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
            ... )
            >>> sim = build_sim(model, "mujoco", 1, cpu_state=True, data={"qpos": [0, 0, 0.09, 1, 0, 0, 0]})
            >>> sim.forward()
            >>> c = sim.contacts()
            >>> c["geom"].tolist(), round(float(c["dist"][0]), 3), c["normal"].tolist()
            ([[0, 1]], -0.01, [[0.0, 0.0, 1.0]])
        """
        d = self._mjdata(world)
        force = np.zeros((d.ncon, 6))
        for i in range(d.ncon):
            mujoco.mj_contactForce(self.mjm, d, i, force[i])
        c = d.contact  # normals from the first geom to the second; forces in the contact frame, normal first
        return {"geom": c.geom.copy(), "dist": c.dist.copy(), "pos": c.pos.copy(), "normal": c.frame[:, :3].copy(),
                "force": force}  # fmt: skip

    def jac(self, body: int, point: Any, world: int = 0) -> np.ndarray:
        """(6, nv): the velocity of world `point` moving with `body`, then the body's angular velocity, as `mj_jac`."""
        out = np.zeros((6, self.mjm.nv))
        mujoco.mj_jac(self.mjm, self._mjdata(world), out[:3], out[3:], np.asarray(point, float), body)
        return out

    def geom_distance(self, geom1: int, geom2: int, distmax: float, world: int = 0) -> Tuple[float, np.ndarray]:
        """Two geoms' signed distance (`distmax` past it) and nearest points `fromto` (6,), as `mj_geomDistance`."""
        fromto = np.zeros(6)
        return float(mujoco.mj_geomDistance(self.mjm, self._mjdata(world), geom1, geom2, distmax, fromto)), fromto

    def ray(
        self,
        pnt: Any,
        vec: Any,
        geomgroup: Optional[Sequence[int]] = None,
        flg_static: bool = True,
        bodyexclude: int = -1,
        world: int = 0,
    ) -> Tuple[float, int]:
        """The first geom along `vec` from `pnt`: its distance in lengths of `vec` (-1: none) and id, as `mj_ray`."""
        geomid = np.zeros(1, np.int32)
        group = None if geomgroup is None else np.asarray(geomgroup, np.uint8)
        d, p, v = self._mjdata(world), np.asarray(pnt, float), np.asarray(vec, float)
        return float(mujoco.mj_ray(self.mjm, d, p, v, group, int(flg_static), bodyexclude, geomid)), int(geomid[0])

    def inverse(self):
        """Recompute `qfrc_inverse` from `qpos`, `qvel` and `qacc`, as `mj_inverse`."""
        self._launch("inverse", lambda: mjw.inverse(self._m, self._d))

    def cast_rays(
        self,
        origins: wp.array,
        directions: wp.array,
        out: Tuple[wp.array, wp.array, wp.array],
        groups: Optional[Sequence[int]] = None,
    ):
        """Cast each world's rays at its geoms (`WarpScene.query_ray`), as `mj_ray` does; static ones as the model has.

        Args:
            origins: Each world's ray origins, `(nworld, rays)` `wp.vec3`.
            directions: Their directions, as `origins`.
            out: Arrays as `origins` to fill: each ray's distance (-1: none), world normal and geom.
            groups: Only the geoms in these MuJoCo groups; default every geom.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><geom type="plane" size="1 1 1"/><body pos="0 0 .5"><freejoint/>'
            >>> sim = build_sim(
            ...     mujoco.MjModel.from_xml_string(xml + '<geom size=".1"/></body></worldbody></mujoco>'), "mjwarp", 2
            ... )
            >>> down = wp.array([[[0, 0, -1], [0, 0, -1]]] * 2, dtype=wp.vec3)  # from z = 1 m, over the ball and beside
            >>> out = wp.zeros((2, 2)), wp.zeros((2, 2), dtype=wp.vec3), wp.zeros((2, 2), dtype=int)
            >>> sim.cast_rays(wp.array([[[0, 0, 1], [0.5, 0, 1]]] * 2, dtype=wp.vec3), down, out)
            >>> out[0].numpy().astype(float).round(6).tolist(), out[2].numpy().tolist()
            ([[0.4, 1.0], [0.4, 1.0]], [[1, 0], [1, 0]])
        """
        from robokit.geom import WarpScene

        if self._ray_scene is None:  # the model's geoms, once; each world's bodies at every cast
            self._ray_scene = WarpScene.from_mujoco(self.mjm, self.device)
            self._T_world_body = wp.empty((self.nworld, self.mjm.nbody), dtype=wp_vec7, device=self.device)
        T_world_body = self._T_world_body
        wp.launch(
            _body_kernel, T_world_body.shape, [self.data.xpos, self.data.xquat], [T_world_body], device=self.device
        )
        self._ray_scene.query_ray(origins, directions, T_world_frame=T_world_body, groups=groups, out=out)

    def set_torch_stream(self):
        """Run torch on Warp's `stream`, so torch and the simulator stay ordered without host syncs; on CPU, a no-op.

        Example:
            >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
            >>> from robokit.sim import build_sim
            >>> import torch
            >>> xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
            >>> (sim := build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2)).set_torch_stream()
            >>> torch.cuda.current_stream().cuda_stream == sim.stream.cuda_stream
            True
        """
        import torch

        if self.stream is not None:  # CPU runs in order already
            torch.cuda.set_stream(wp.stream_to_torch(self.stream))

    def set_random(
        self,
        field: str,
        index: Tuple[Any, ...],
        low: Union[float, Sequence[float]],
        high: Union[float, Sequence[float]],
        log: bool = False,
        add: bool = False,
        scale: bool = False,
        rng: Optional[np.random.Generator] = None,
    ):
        """Set (`add`: offset, `scale`: multiply) `model.<field>[:, *index]` by a uniform draw per world, low to high.

        Args:
            field: After `body_mass`, `body_inertia`, `body_ipos` or `body_iquat`, it runs `set_const()`.
            index: Index into `model.<field>`'s axes after the world axis.
            low: Lower bound, broadcast to the trailing axes.
            high: Upper bound, broadcast to the trailing axes.
            log: Draw log-uniformly.
            add: Offset the current values by the draw instead of setting them.
            scale: Multiply the current values by the draw instead of setting them.
            rng: Random generator; None: the sim's own (`rng`), drawn again at each `reseed`.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
            >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 8)
            >>> sim.set_random("geom_friction", (0, 0), 0.5, 1.0)  # sliding friction
            >>> friction = sim.model.geom_friction.numpy()[:, 0, 0]
            >>> bool(((friction >= 0.5) & (friction <= 1.0)).all()), len(set(friction.tolist()))
            (True, 8)
            >>> sim.set_random("body_ipos", (1,), (-0.01, -0.01, 0.0), (0.01, 0.01, 0.0), add=True)  # center of mass
            >>> float(abs(sim.model.body_ipos.numpy()[:, 1, 2]).max())
            0.0
        """
        if rng is None:
            self.randomize(lambda sim, rng: sim.set_random(field, index, low, high, log, add, scale, rng), [field])
            return
        array = getattr(self.model, field)
        values = array.numpy()
        lo = np.asarray(low, dtype=float)
        hi = np.asarray(high, dtype=float)
        target = values[(slice(None), *index)]
        shape = (self.nworld,) + (1,) * (target.ndim - 1 - lo.ndim) + lo.shape
        u = rng.random(shape)
        draw = lo * (hi / lo) ** u if log else lo + (hi - lo) * u
        values[(slice(None), *index)] = target + draw if add else target * draw if scale else draw
        array.assign(values)
        if field in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
            self.set_const()

    def randomize(self, fn: Callable[["Sim", np.random.Generator], Any], fields: Sequence[str]):
        """Run `fn(sim, rng)`, which redraws the model's `fields` from the sim's `rng`, now and at each `reseed`."""
        if self.rng is None:
            try:
                import torch

                seed = torch.initial_seed()
            except ImportError:  # no torch: unseeded
                seed = None
            self.rng, self._randomizers, self._unrandomized = np.random.default_rng(seed), [], {}
        for field in fields:
            if field not in self._unrandomized:
                self._unrandomized[field] = getattr(self.model, field).numpy().copy()
        self._randomizers.append((fn, fields))
        fn(self, self.rng)

    def reseed(self, seed: int):
        """Redraw what `randomize` drew from `rng` as a build seeded with `seed` would (`Env.reset(seed=...)`)."""
        if self.rng is None:  # nothing drawn yet: later draws take torch's seed
            return
        randomizers, self._randomizers = self._randomizers, []
        for field, values in self._unrandomized.items():
            getattr(self.model, field).assign(values)
        self.rng = np.random.default_rng(seed)
        for fn, fields in randomizers:
            self.randomize(fn, fields)

    def step(self, refresh: Union[bool, Literal["kinematics"]] = False, *, rollout: bool = False):
        """Advance `substeps` physics steps (`substep_sensordata[k]`); `refresh`: the final state's derived fields."""
        raise NotImplementedError

    def kinematics(self):
        """Recompute body, geom, site and camera frames (and flex vertices) from `qpos`."""
        self._launch("kinematics", self._kinematics)

    def _kinematics(self):
        mjw.kinematics(self._m, self._d)
        if self.mjm.nflex:
            mjw.flex(self._m, self._d)
        if self.mjm.ncam:
            mjw.camlight(self._m, self._d)

    def com_pos(self):
        """Recompute `subtree_com` (subtree centers of mass), `cinert` and `cdof` from the positions, as `mj_comPos`."""
        self._launch("com_pos", lambda: mjw.com_pos(self._m, self._d))

    def forward(self):
        """Recompute every derived quantity, accelerations and `sensordata` included, as `mj_forward`."""
        self._launch("forward", lambda: mjw.forward(self._m, self._d))

    def reset(self, mask: wp.array):
        """Return the worlds where `mask` is set to their initial state, static geoms to their current rows.

        Args:
            mask: (nworld,), bool or int; read on the device, with no host syncs.
        """

        def body():
            m, d = self._m, self._d
            for out, value in self._initial:
                wp.launch(_reset_kernel, dim=out.shape, inputs=[self._mask, value], outputs=[out])
            self._kinematics()
            # static geoms from the current `body_pos`, `body_quat`, `geom_pos`, `geom_quat`
            inputs = [self._mask, self._static, m.geom_bodyid, m.geom_pos, m.geom_quat, d.xpos, d.xquat]
            outputs = [d.geom_xpos, d.geom_xquat, d.geom_xmat if self._matrices else None]
            wp.launch(_static_kernel, (self.nworld, len(self._static)), inputs, outputs)

        here = mask if mask.device == self.device else wp.clone(mask, device=self.device)  # e.g. CUDA for a CPU sim
        wp.launch(_mask_kernel, dim=self.nworld, inputs=[here], outputs=[self._mask], device=self.device)
        self._launch("reset", body)

    def reset_batch(self, edit: Callable, ids: Any, fields: Sequence[str], settle_steps: int, refresh: Any):
        """Edit selected worlds of one model in a packed batch and copy their new state back to `ids`."""
        n = ids.numel()
        sim = self
        if n != self.nworld:
            if self._reset_scratch is None or self._reset_scratch.nworld < n:
                self._reset_scratch = self.resized(min(self.nworld, 1 << (n - 1).bit_length()))
                self._reset_scratch.set_torch_stream()
            sim = self._reset_scratch
        active = wp.ones(sim.nworld, dtype=int, device=sim.device)
        data = sim.data.torch
        sim.reset(active)
        data.qfrc_applied.zero_()
        if settle_steps:
            sim.forward()
        edit(sim, ids)
        if settle_steps:
            sim._launch("reset_step2", lambda: mjw.step2(sim._m, sim._d))
            for _ in range(settle_steps - 1):
                sim.step(refresh=False)
            data.time.zero_()
        if "geom_pos" in fields:
            # Update welded geom poses after edits to their per-world model rows.
            inputs = [
                active,
                sim._static,
                sim._m.geom_bodyid,
                sim._m.geom_pos,
                sim._m.geom_quat,
                sim._d.xpos,
                sim._d.xquat,
            ]
            outputs = [sim._d.geom_xpos, sim._d.geom_xquat, sim._d.geom_xmat if sim._matrices else None]
            with wp.ScopedDevice(sim.device):
                wp.launch(_static_kernel, (sim.nworld, len(sim._static)), inputs, outputs)
        if refresh == "kinematics":
            sim.kinematics()
        else:
            sim.forward()
        if sim is not self:
            rotations = (
                "xquat",
                "geom_xquat",
                "site_xquat",
                *(name for name in ("xiquat", "xmat", "ximat", "geom_xmat", "site_xmat") if name in vars(data)),
            )
            for name in (
                *_STATE,
                *rotations,
                "qfrc_applied",
                "sensordata",
                "xpos",
                "xipos",
                "geom_xpos",
                "site_xpos",
                "cam_xpos",
                "cam_xmat",
                "light_xpos",
                "light_xdir",
            ):
                getattr(self.data.torch, name)[ids] = getattr(data, name)[:n]
            for field in fields:
                wp.to_torch(getattr(self.model, field))[ids] = wp.to_torch(getattr(sim.model, field))[:n]

    def contact_mask(self) -> Any:
        """Find collisions at the current positions without taking a physics step."""
        if self._contact_mask is None:
            self._contact_mask = wp.zeros(self.nworld, dtype=int, device=self.device)
        hit = self._contact_mask
        model, data = self._m, self._d

        def find_contacts():
            mjw.kinematics(model, data)
            mjw.collision(model, data)
            hit.zero_()
            wp.launch(
                _contact_mask_kernel, data.naconmax, inputs=[data.contact.worldid, data.nacon, hit], device=self.device
            )

        self._launch("reset_contacts", find_contacts)
        return wp.to_torch(hit).bool() | (wp.to_torch(data.nacon) > data.naconmax)

    def set_scene(self, mask: wp.array, scene: wp.array):
        """Give the worlds where `mask` is set scene `scene[w]`'s model rows; their static geoms move at `reset()`.

        Args:
            mask: (nworld,), read on the device, with no host syncs.
            scene: (nworld,), int.

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
            >>> scenes = [mujoco.MjSpec.from_string(xml), mujoco.MjSpec.from_string(xml.replace(".1", ".2"))]
            >>> sim = build_sim(scenes, "mjwarp", [2, 2])
            >>> sim.set_scene(wp.array([True, False, False, False]), wp.array([1, 0, 0, 0], dtype=int))
            >>> (sim.model.geom_size.numpy()[:, 0, 0] > 0.15).tolist()  # world 0: the big ball
            [True, False, True, True]
        """
        here = mask if mask.device == self.device else wp.clone(mask, device=self.device)  # e.g. CUDA for a CPU sim
        wp.launch(_mask_kernel, dim=self.nworld, inputs=[here], outputs=[self._mask], device=self.device)
        for out, rows in self._scene_rows:
            wp.launch(_scene_kernel, dim=out.shape, inputs=[self._mask, scene, rows], outputs=[out], device=self.device)

    def set_scenes(self, scenes: Sequence[mujoco.MjSpec]):
        """Swap in `scenes`, one per scene of the simulator's, keeping its graphs; every world restarts at its scene's.

        Raises:
            ValueError: If `scenes` don't merge into its geoms, pairs and bodies (a template scene can lead both lists).

        Example:
            >>> # xdoctest: +REQUIRES(module:mujoco_warp)
            >>> from robokit.sim import build_sim
            >>> xml = '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
            >>> scenes = lambda *r: [mujoco.MjSpec.from_string(xml.replace(".1", str(x))) for x in r]
            >>> sim = build_sim(scenes(0.1, 0.2), "mjwarp", [1, 1])
            >>> sim.set_scenes(scenes(0.3, 0.4))
            >>> sim.model.geom_size.numpy()[:, 0, 0].astype(float).round(2).tolist(), sim.graph_revision
            ([0.3, 0.4], 0)
        """
        model, hulls, initial, values = self.merge_scenes(scenes)
        layout = ("ngeom", "npair", "nbody", "njnt", "nsite", "geom_bodyid", "geom_type", "pair_geom1", "pair_geom2")
        if len(initial) != len(self._counts) or any(
            not np.array_equal(getattr(model, k), getattr(self.mjm, k)) for k in layout
        ):
            raise ValueError("scenes must be as many as the simulator's and merge into its geoms, pairs and bodies")
        revision = self.graph_revision
        with wp.ScopedDevice(self.device):
            for name in [*_MESHES, "npolygonmax", "nmeshdegmax"]:  # sizes: the largest any scenes needed
                if not hasattr(hulls, name):  # (MuJoCo before 3.8 sizes no polygons)
                    continue
                x, old = int(getattr(hulls, name)), getattr(self._m, name)
                grow = name in ("npolygonmax", "nmeshdegmax") and x > old  # the graphs size collision buffers by these
                setattr(self.model if grow else self._m, name, max(x, old))
            for name in [
                f for fields in _MESHES.values() for f in fields
            ]:  # `hulls`' meshes: each mesh's hull, which `model` lacks
                old, x = getattr(self._m, name), getattr(hulls, name)
                if len(x) > old.shape[0]:  # larger meshes than ever: new arrays with room to grow, the graphs drop
                    setattr(self.model, name, wp.empty(len(x) * 3 // 2, dtype=old.dtype))
                if len(x):  # the meshes' addresses stay within
                    wp.copy(getattr(self._m, name), wp.array(np.ascontiguousarray(x), dtype=old.dtype), count=len(x))
            self._scene_rows = []
            ones = wp.ones(self.nworld, dtype=int)
            for f, x in values.items():  # each world its scene's rows, copied on the device
                field, differ = getattr(self._m, f), not (x == x[:1]).all()
                if differ and field.shape[0] != self.nworld:  # a field the scenes first differ in: a row per world
                    field = wp.empty((self.nworld, *field.shape[1:]), dtype=field.dtype)
                    setattr(self.model, f, field)
                if field.shape[0] != self.nworld:
                    field.assign(x[:1])
                    continue
                rows = wp.array(x, dtype=field.dtype).reshape((len(x), -1))
                flat = field.reshape((self.nworld, -1))
                wp.launch(_scene_kernel, dim=flat.shape, inputs=[ones, self._scene, rows], outputs=[flat])
                self._scene_rows += [(flat, rows)] if differ else []
            scene = np.repeat(np.arange(len(initial)), self._counts)
            for f, (_, value) in zip(_STATE, self._initial):
                value.assign(np.stack([d[f] for d in initial])[scene].reshape(value.shape))
        if self._graphs.revision != revision:
            self._graphs.revision = revision + 1
        self.mjm, self._args["model"] = model, scenes
        self.reset(ones)  # each world from its scene's initial state, its static geoms too

    def _launch(self, name: Optional[str], body: Callable[[], None]):
        """Run `body` into an enclosing capture, directly on the CPU or without a `name`, else as a cached graph."""
        run = body
        if self._matrices:  # MuJoCo Warp before 4.1: then 4.1's geom and site quaternions from the bodies' `xquat`
            m, d = self._m, self._d
            inputs = [d.xquat, m.geom_bodyid, m.geom_quat, m.site_bodyid, m.site_quat]
            n = (self.nworld, max(m.ngeom, m.nsite, 1))

            def with_quaternions():
                body()
                wp.launch(_xquat_kernel, n, inputs, [d.geom_xquat, d.site_xquat])

            run = with_quaternions
        sort_context = None
        if self.sort_pairs:
            from mujoco_warp._src import collision_driver

            if collision_driver._narrowphase is not Sim._pair_narrowphase:
                with Sim._pair_sort_lock:
                    narrowphase = collision_driver._narrowphase
                    if narrowphase is not Sim._pair_narrowphase:
                        Sim._pair_narrowphase = collision_driver._narrowphase = _by_pair(narrowphase)
            sort_context = self._pair_sort_model.set(self._m)
        try:
            with wp.ScopedDevice(self.device):
                stream = wp.get_stream() if self.device.is_cuda else None
                if (
                    stream is not None and stream.is_capturing
                ):  # inside an enclosing capture: record the kernels into it
                    external = stream not in self.device.captures  # not started by Warp, e.g. torch's
                    conditional = self._m.opt.graph_conditional
                    # In a capture Warp did not start, the solver runs all iterations: an early stop would pause it.
                    self._m.opt.graph_conditional = conditional and not external
                    if external:  # tell Warp about it, as its own launches and allocations need
                        wp.capture_begin(stream=stream, external=True, capture_mode=wp.CaptureMode.GLOBAL)
                    run()
                    if external:
                        wp.capture_end(stream=stream)
                    self._m.opt.graph_conditional = conditional
                elif stream is None or name is None:
                    run()
                else:
                    if name not in self._graphs:
                        wp.synchronize_device()
                        if not self._graphs:
                            gc.collect()  # Clear cycles before allocating the first graph for these arrays.
                        gc_enabled = gc.isenabled()
                        gc.disable()
                        try:
                            with wp.ScopedCapture() as capture:
                                run()
                        finally:
                            if gc_enabled:
                                gc.enable()
                        self._graphs[name] = capture.graph
                    wp.capture_launch(self._graphs[name])
        finally:
            if sort_context is not None:
                self._pair_sort_model.reset(sort_context)

    # --- mixed scenes ---------------------------------------------------------
    @staticmethod
    def merge_scenes(
        specs: Sequence[mujoco.MjSpec],
    ) -> Tuple[mujoco.MjModel, mujoco.MjModel, List[Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
        """Merge `specs` as a simulator of several scenes does (CPU work: a worker thread's), or reuse the same specs'.

        Returns:
            model: One model of the template's geoms and every scene's meshes.
            hulls: The same with each mesh's hull.
            initial: Each scene's initial state.
            values: Each scene's values `(nscene, ...)`.
        """
        cache, key = Sim._merged, tuple(map(id, specs))  # specs it keeps alive; edits inside one go unseen
        with Sim._merged_lock:
            merged = cache.get(key)
        if merged is None:
            merged = (list(specs), Sim._merge_scenes(specs))
            with Sim._merged_lock:
                cache[key] = merged
                while len(cache) > 6:
                    cache.pop(next(iter(cache)))
        return merged[1]

    @staticmethod
    def _merge_scenes(
        specs: Sequence[mujoco.MjSpec],
    ) -> Tuple[mujoco.MjModel, mujoco.MjModel, List[Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
        """Merge `specs` into the one with the most geoms; others' geoms match its own by name (unnamed: by place)."""
        unique = list({id(s): s for s in specs}.values())  # a spec listed twice compiles once
        sizes = ("nq", "nv", "nu", "na", "nbody", "njnt", "nsite", "nsensordata")
        # Each scene's values: the per-world geom, pair, body, site fields but `geom_matid` (materials do not join).
        fields = [
            f for f in sorted(_BATCHED) if f.split("_")[0] in ("geom", "pair", "body", "site") and f != "geom_matid"
        ]
        kept = [*fields, "dof_invweight0", "qpos0", "body_geomnum", "body_geomadr", "geom_bodyid", "geom_type",
                "geom_dataid", "geom_contype", "geom_conaffinity", "pair_geom1", "pair_geom2", "mesh_graphadr"]  # fmt: skip

        def summary(s: mujoco.MjSpec) -> Dict[str, Any]:
            """What the merge reads of `s`'s model: a copy's, so `s` keeps no compiled meshes (60 MB for a hand)."""
            m = s.copy().compile()
            vert = lambda k: m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            face = lambda k: m.mesh_face[m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]]
            return {**{k: getattr(m, k).copy() for k in kept}, "sizes": [getattr(m, k) for k in sizes],
                    "gravity": m.opt.gravity.copy(),
                    "geoms": [m.geom(k).name for k in range(m.ngeom)], "meshes": [m.mesh(k).name for k in range(m.nmesh)],
                    "contents": [hashlib.blake2b(vert(k).tobytes() + face(k).tobytes()).digest() for k in range(m.nmesh)]}  # fmt: skip

        with Sim._merged_lock:
            compiled = {id(s): Sim._summaries[id(s)][1] for s in unique if id(s) in Sim._summaries}
        todo = [s for s in unique if id(s) not in compiled]
        with ThreadPoolExecutor(min(32, len(todo) or 1)) as pool:  # MuJoCo compiles off the GIL: 200 Sharpa scenes 2x
            compiled.update((id(s), m) for s, m in zip(todo, pool.map(summary, todo)))
        with Sim._merged_lock:
            for s in todo:
                Sim._summaries[id(s)] = (s, compiled[id(s)])
                while len(Sim._summaries) > 512:
                    Sim._summaries.pop(next(iter(Sim._summaries)))
        scenes = [compiled[id(s)] for s in specs]
        t = int(np.argmax([len(m["geoms"]) for m in scenes]))  # the template
        T = scenes[t]
        for m in scenes:
            if m["sizes"] != T["sizes"] or (m["body_geomnum"] > T["body_geomnum"]).any():
                raise ValueError(f"scenes must match in {', '.join(sizes)}, and one have the most geoms on every body")
            if not np.allclose(m["gravity"], T["gravity"]):  # every world steps with the template's options
                raise ValueError(f"scenes must share their gravity: {m['gravity']} is not {T['gravity']}")

        # a mesh no earlier one matches joins the template's spec as `<name>__<scene>`; scenes sharing a mesh share it
        spec = specs[t].copy()
        # MjSpec copies no element across specs, so these attributes carry a mesh over (its material may not exist).
        copied = [
            "content_type",
            "scale",
            "refpos",
            "refquat",
            "inertia",
            "maxhullvert",
            "smoothnormal",
            "uservert",
            "userface",
        ]
        meshes = [list(m["meshes"]) for m in scenes]  # each scene's meshes' names in the model
        known = dict(zip(T["contents"], T["meshes"]))  # each mesh in the merge, by its content's hash
        # MuJoCo builds hulls only for colliding geoms: `hulls` adds one, on an unused bit, on each mesh lacking one
        lacking = [T["meshes"][k] for k in np.flatnonzero(T["mesh_graphadr"] < 0)]
        for i, s in enumerate(specs):
            for k, name in enumerate(meshes[i] if i != t else []):
                c = scenes[i]["contents"][k]
                if c not in known:
                    known[c] = f"{name}__{i}"
                    mesh = s.mesh(name)
                    file = str(Path(s.modelfiledir, s.meshdir, mesh.file).resolve()) if mesh.file else ""
                    spec.add_mesh(name=known[c], file=file, **{f: getattr(mesh, f) for f in copied})
                    lacking.append(known[c])
                meshes[i][k] = known[c]
        used = np.bitwise_or.reduce(np.r_[T["geom_contype"], T["geom_conaffinity"]])
        unused = int(~used & (used + 1))
        with_hulls = spec.copy()
        for name in lacking:
            with_hulls.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=unused, conaffinity=0)
        with ThreadPoolExecutor(2) as pool:  # both at once
            model, hulls = pool.map(lambda s: s.compile(), [spec, with_hulls])

        values = {f: np.repeat(getattr(model, f)[None], len(scenes), 0) for f in [*fields, "dof_invweight0", "qpos0"]}
        geoms = {model.geom(k).name: k for k in range(model.ngeom)}
        pairs = {(g1, g2): p for p, (g1, g2) in enumerate(zip(model.pair_geom1, model.pair_geom2))}
        for i, m in enumerate(
            scenes
        ):  # `geom_` and `pair_` values at its geoms' (by name, else place) and pairs' places
            body = m["geom_bodyid"]
            place = model.body_geomadr[body] + np.arange(len(m["geoms"])) - m["body_geomadr"][body]
            g = np.array([geoms[name] if name else place[k] for k, name in enumerate(m["geoms"])], int)
            p = np.array([pairs[g[a], g[b]] for a, b in zip(m["pair_geom1"], m["pair_geom2"])], int)
            for f in values:
                index = g if f.startswith("geom_") else p if f.startswith("pair_") else slice(None)
                values[f][i][index] = m[f]
            mesh = m["geom_type"] == mujoco.mjtGeom.mjGEOM_MESH
            values["geom_dataid"][i][g[mesh]] = [model.mesh(meshes[i][k]).id for k in m["geom_dataid"][mesh]]
            lacks = np.setdiff1d(np.arange(model.ngeom), g)
            values["geom_margin"][i][lacks] = _NO_CONTACT_MARGIN
            values["geom_gap"][i][lacks] = 0
            lacks = np.setdiff1d(np.arange(model.npair), p)
            values["pair_margin"][i][lacks] = _NO_CONTACT_MARGIN
            values["pair_gap"][i][lacks] = 0
        # each scene's defaults, as its `mujoco.MjData`'s (whose allocations cost more than the rest of the merge)
        nv, nu, na = model.nv, model.nu, model.na
        initial = [
            {"qpos": m["qpos0"].copy(), "qvel": np.zeros(nv), "act": np.zeros(na), "ctrl": np.zeros(nu),
                 "qacc_warmstart": np.zeros(nv), "time": np.zeros(1)}
            for m in scenes
        ]  # fmt: skip
        return model, hulls, initial, values  # each scene's initial state, not its compiled model: much smaller
