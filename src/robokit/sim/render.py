# pyright: reportMissingImports=false
"""`RenderConfig`: a camera in every world of a `Sim`, drawn by MuJoCo Warp, RTX (ovrtx) or MuJoCo's OpenGL."""

import importlib.util
import math
import re
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, Union

import numpy as np
import warp as wp


if TYPE_CHECKING:
    import torch

    from robokit.sim import Sim

Camera = Union[str, int, Sequence[float], np.ndarray]
"""An MJCF camera's name or id, or `T_world_cam` as 7D `(x, y, z, qw, qx, qy, qz)`: `(7,)`, or `(nworld, 7)`."""


def _groups(mjm: Any) -> List[int]:
    """The visible geom groups 0-2, and 3-5 when a moving body has geoms only there (a collision-only robot)."""
    moving = mjm.body_weldid[mjm.geom_bodyid] != 0
    hidden = set(mjm.geom_bodyid[moving & (mjm.geom_group >= 3)]) - set(mjm.geom_bodyid[moving & (mjm.geom_group < 3)])
    return [0, 1, 2, 3, 4, 5] if hidden else [0, 1, 2]


# ovrtx's stage: world 0 references the scene's USD and holds the camera; lights unless the USD has its own.
_WORLD_USDA = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{{
    def Xform "envs"
    {{
        def Xform "env_0" (
            prepend references = @{usd}@
        )
        {{
            uniform token primvars:omni:scenePartition = "env_0"
            def Camera "camera"
            {{
                float2 clippingRange = (0.01, 1000)
                float focalLength = {focal}
                float horizontalAperture = 1
                float verticalAperture = {aspect}
                float fStop = 0
                uniform token omni:scenePartition = "env_0"
            }}
        }}
    }}
{lights}
}}
"""
_LIGHTS_USDA = """
    def DomeLight "dome_light"
    {
        float inputs:intensity = 200
    }
    def DistantLight "sun" (
        prepend apiSchemas = ["ShadowAPI"]
    )
    {
        float inputs:angle = 2
        float inputs:intensity = 800
        quatf xformOp:orient = (0.9659258, 0.2588190, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:orient"]
    }
"""
# The tiled render product: one tile per world's camera, row-major.
_RENDER_USDA = """#usda 1.0
(
    defaultPrim = "Render"
)
def Scope "Render"
{{
    def RenderProduct "Tiled" (
        prepend apiSchemas = ["OmniRtxSettingsCommonAdvancedAPI_1"]
    )
    {{
        rel camera = [</World/envs/env_0/camera>]
        uint[] deviceIds = [{gpu}]
        token omni:rtx:rendermode = "RealTimePathTracing"
        bool omni:rtx:rt:ecoMode:enabled = false
        token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        rel orderedVars = [{vars}]
        uniform int2 resolution = ({width}, {height})
{product}
    }}
    def "Vars"
    {{
        def RenderVar "LdrColor"
        {{
            uniform string sourceName = "LdrColor"
        }}
        def RenderVar "Depth"
        {{
            uniform string sourceName = "DistanceToImagePlaneSD"
        }}
    }}
}}
"""


@wp.kernel
def _unpack_kernel(
    packed: wp.array2d(dtype=wp.uint32),
    depth: wp.array2d(dtype=float),
    rgb_out: wp.array3d(dtype=wp.uint8),
    depth_out: wp.array2d(dtype=float),
):
    """MuJoCo Warp's pixels (`0xAARRGGBB`) as RGB bytes, its depths (0: nothing hit) as `inf`."""
    w, p = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]
    c = packed[w, p]
    rgb_out[w, p, 0] = wp.uint8((c >> wp.uint32(16)) & wp.uint32(255))
    rgb_out[w, p, 1] = wp.uint8((c >> wp.uint32(8)) & wp.uint32(255))
    rgb_out[w, p, 2] = wp.uint8(c & wp.uint32(255))
    if depth_out.shape[0] > 0:
        z = depth[w, p]
        depth_out[w, p] = wp.where(z > 0.0, z, wp.inf)


class _With:
    """`base`'s attributes, with `fields` in place of some."""

    def __init__(self, base: Any, **fields: Any):
        self.__dict__.update(fields, _base=base)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_base"], name)


def _world_cam(camera: Any, nworld: int) -> Tuple[np.ndarray, np.ndarray]:
    """A pose camera's `t_world_cam` `(nworld, 3)` and `R_world_cam` `(nworld, 3, 3)`."""
    from robokit.xform.numpy import quaternion_to_matrix

    T_world_cam = np.broadcast_to(np.asarray(camera, dtype=float), (nworld, 7))
    q_wxyz = T_world_cam[:, 3:] / np.linalg.norm(T_world_cam[:, 3:], axis=1, keepdims=True)
    return T_world_cam[:, :3].copy(), quaternion_to_matrix(q_wxyz)


class MujocoRenderer:
    """MuJoCo Warp's batched ray tracer (`mjw.render`): every world at once, with the MJCF's lights and textures.

    Args:
        sim: Any `Sim`, on any backend.
        camera: An MJCF camera, as each world moves it, or a pose camera (`Camera`).
        width: Pixels across.
        height: Pixels down.
        fovy: A pose camera's vertical field of view (deg).
        depth: Also fill `depth` `(nworld, height, width)`: distance to the image plane (m), `inf` where nothing is.
        segmentation: Also expose `segmentation` `(nworld, height, width, 2)`: object ID and type, -1 for misses.
        options: `mjw.create_render_context`'s, e.g. `use_shadows=True`.
    """

    # The render context's fields that its cameras set (`mjw.create_render_context`), the rest is the scene's.
    CAMERA_FIELDS = (
        "nrender", "cam_res", "cam_id_map", "ray", "ray_offset", "aa_accum", "total_rays", "has_orthographic_camera",
        "rgb_data", "rgb_adr", "render_rgb", "depth_data", "depth_adr", "render_depth", "seg_data", "seg_adr", "render_seg",
        "any_rgb", "any_seg",
    )  # fmt: skip
    refresh: bool = True
    """Pose the bodies from `qpos` before each picture: a step leaves them at its last substep's start."""

    def __init__(
        self,
        sim: "Sim",
        camera: Camera,
        width: int,
        height: int,
        fovy: float = 45.0,
        depth: bool = False,
        segmentation: bool = False,
        **options: Any,
    ):
        import mujoco
        import mujoco_warp as mjw
        import torch

        self.sim, self.size, mjm, n = sim, (height, width), sim.mjm, sim.nworld
        options = {
            "cam_res": (width, height),
            "render_rgb": True,
            "render_depth": depth,
            "render_seg": segmentation,
            "enabled_geom_groups": _groups(mjm),
            **options,
        }
        with wp.ScopedDevice(sim.device):
            if isinstance(camera, (str, int)):  # the model's camera, which the sim moves
                self.rc = mjw.create_render_context(mjm, n, cam_active=[mjm.camera(camera).id], **options)
                self.data = sim._d
            else:  # a camera of its own: the scene's context with the rays of a model of just that camera
                self.rc = mjw.create_render_context(mjm, n, **{**options, "cam_active": []})
                xml = f'<mujoco><worldbody><geom size="1"/><camera fovy="{fovy}"/></worldbody></mujoco>'
                rays = mjw.create_render_context(mujoco.MjModel.from_xml_string(xml), n, **options)
                for field in self.CAMERA_FIELDS:
                    if field in vars(rays):  # `aa_accum` until MuJoCo Warp 4.1, `any_rgb` and `any_seg` from it
                        setattr(self.rc, field, getattr(rays, field))
                t_world_cam, R_world_cam = _world_cam(camera, n)
                cam_xpos = wp.array(t_world_cam[:, None], dtype=wp.vec3)
                self.data = _With(sim._d, cam_xpos=cam_xpos, cam_xmat=wp.array(R_world_cam[:, None], dtype=wp.mat33))
        self.depth: Optional[torch.Tensor] = None
        self.segmentation: Optional[torch.Tensor] = None
        if segmentation:
            self.segmentation = wp.to_torch(self.rc.seg_data).view(n, height, width, 2)
        self._depth = wp.zeros((0, 1), dtype=float, device=sim.device)  # the kernel's output: none
        if depth:
            self.depth = torch.zeros((n, height, width), device=wp.device_to_torch(sim.device))
            self._depth = wp.from_torch(self.depth.view(n, -1))

    def render(self) -> "torch.Tensor":
        """Every world as it is now, uint8 RGB `(nworld, height, width, 3)`, on the sim's stream."""
        import mujoco_warp as mjw
        import torch

        sim, (height, width) = self.sim, self.size
        rgb = torch.empty((sim.nworld, height, width, 3), dtype=torch.uint8, device=wp.device_to_torch(sim.device))
        if self.refresh:
            sim.kinematics()
        with wp.ScopedDevice(sim.device):
            mjw.refit_bvh(sim._m, self.data, self.rc)
            mjw.render(sim._m, self.data, self.rc)
            wp.launch(
                _unpack_kernel,
                dim=(sim.nworld, height * width),
                inputs=[self.rc.rgb_data, self.rc.depth_data],
                outputs=[wp.from_torch(rgb.view(sim.nworld, -1, 3)), self._depth],
            )
        return rgb

    def close(self):
        """Nothing to release: Warp frees the render context's buffers with it."""


class GLRenderer:
    """MuJoCo's OpenGL renderer (`mjr_render`) over EGL, world by world, of each world's poses as they are (no forward).

    Args:
        sim: Any `Sim`: a CPU sim (`cpu_state=True`, one world) draws its own `MjData`, another its worlds' copies.
        camera: An MJCF camera's name or id.
        width: Pixels across.
        height: Pixels down.
        fovy: Unused: an MJCF camera has its own.
        depth: Also fill `depth` `(nworld, height, width)`: distance to the image plane (m), as robosuite reads it.
        hidden: Geom groups not drawn, e.g. `(0,)` for robosuite's collision geoms.
        maxgeom: The scene's most geoms (robosuite's 10,000).

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
        >>> import mujoco
        >>> from robokit.sim import build_sim
        >>> xml = '<mujoco><worldbody><camera name="top" pos="0 0 2"/><geom size=".1" rgba="1 0 0 1"/></worldbody>'
        >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml + "</mujoco>"), "mujoco", 1, cpu_state=True)
        >>> sim.forward()
        >>> camera = GLRenderer(sim, "top", 32, 24, depth=True)
        >>> rgb = camera.render()
        >>> rgb.shape, rgb[0, 12, 16].argmax().item(), round(float(camera.depth[0, 12, 16]), 2)  # the ball, 1.9 m down
        (torch.Size([1, 24, 32, 3]), 0, 1.9)
    """

    def __init__(
        self,
        sim: "Sim",
        camera: Camera,
        width: int,
        height: int,
        fovy: float = 45.0,
        depth: bool = False,
        segmentation: bool = False,
        hidden: Sequence[int] = (),
        maxgeom: int = 10_000,
    ):
        import mujoco
        import torch
        from mujoco.egl import GLContext

        if not isinstance(camera, (str, int)) or segmentation:
            raise ValueError("the GL renderer draws an MJCF camera's RGB and depth")
        self.sim, self.size, mjm = sim, (height, width), sim.mjm
        mjm.vis.global_.offwidth = max(width, mjm.vis.global_.offwidth)
        mjm.vis.global_.offheight = max(height, mjm.vis.global_.offheight)
        self.gl = GLContext(mjm.vis.global_.offwidth, mjm.vis.global_.offheight)
        self.gl.make_current()
        self.context = mujoco.MjrContext(mjm, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.scene, self.option = mujoco.MjvScene(mjm, maxgeom=maxgeom), mujoco.MjvOption()
        for group in hidden:
            self.option.geomgroup[group] = 0
        self.camera = mujoco.MjvCamera()
        self.camera.type, self.camera.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, mjm.camera(camera).id
        self.rect = mujoco.MjrRect(0, 0, width, height)
        near, far = mjm.vis.map.znear * mjm.stat.extent, mjm.vis.map.zfar * mjm.stat.extent
        self.near, self.ratio = np.float32(near), np.float32(1.0 - near / far)  # float32 math, as NumPy 1's
        self.depth: Optional[torch.Tensor] = torch.zeros((sim.nworld, height, width)) if depth else None
        self.segmentation = None

    def render(self) -> "torch.Tensor":
        """Every world as it is now, uint8 RGB `(nworld, height, width, 3)` on the CPU, top row first."""
        import mujoco
        import torch

        (height, width), sim = self.size, self.sim
        rgb, raw = np.empty((sim.nworld, height, width, 3), np.uint8), np.empty((height, width), np.float32)
        self.gl.make_current()
        for world in range(sim.nworld):
            data = sim._mjdata(world)
            mujoco.mjv_updateScene(
                sim.mjm, data, self.option, mujoco.MjvPerturb(), self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene
            )
            mujoco.mjr_render(self.rect, self.scene, self.context)
            mujoco.mjr_readPixels(rgb[world], raw if self.depth is not None else None, self.rect, self.context)
            if self.depth is not None:  # robosuite's `get_real_depth_map`
                self.depth[world] = torch.from_numpy((self.near / (np.float32(1.0) - raw * self.ratio))[::-1].copy())
        return torch.from_numpy(rgb[:, ::-1].copy())

    def close(self):
        """Free the GL context."""
        self.context.free()
        self.gl.free()


class OvrtxRenderer:
    """RTX path tracing (ovrtx) of the scene's USD: one tiled picture of every world, its bodies posed from `sim.data`.

    Args:
        sim: Any `Sim` on a GPU: MuJoCo-layout data `xpos`, `xquat` (and `cam_xpos`, `cam_xmat` for an MJCF camera).
        camera: An MJCF camera, as each world moves it, or a pose camera (`Camera`).
        width: Pixels across.
        height: Pixels down.
        fovy: A pose camera's vertical field of view (deg); an MJCF camera's is its `fovy`.
        depth: Also fill `depth` `(nworld, height, width)`: distance to the image plane (m), `inf` where nothing is.
        usd: The scene's USD, a rigid body per MuJoCo body of its name (`body{i}` if unnamed); None: `to_usd(sim.mjm)`.
        pictured: Only the first this many worlds get pictures (the others' stay black); None: every world.
        world: USDA prims under `/World` that every world shares (a dome light), in place of the default lights.
        product: More RTX settings of the render product, USDA attribute lines (e.g. its background's source).
        spacing: The worlds this far apart (m) on a square grid, else all at the origin: lights reach neighbours.

    Example:
        >>> # xdoctest: +REQUIRES(module:ovrtx)
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
        >>> import mujoco
        >>> from robokit.sim import build_sim
        >>> xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1" rgba="1 0 0 1"/></body>'
        >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml + "</worldbody></mujoco>"), "mjwarp", 2)
        >>> rgb = OvrtxRenderer(sim, (0, 0, 2, 1, 0, 0, 0), 32, 24).render()  # 1 m above the ball, looking down
        >>> rgb.shape, rgb[:, 12, 16].argmax(-1).tolist()  # the ball, red, in the middle of each picture
        (torch.Size([2, 24, 32, 3]), [0, 0])
    """

    refresh: bool = True
    """Pose the bodies from `qpos` before each picture: a step leaves them at its last substep's start."""

    def __init__(
        self,
        sim: "Sim",
        camera: Camera,
        width: int,
        height: int,
        fovy: float = 45.0,
        depth: bool = False,
        usd: Optional[str] = None,
        pictured: Optional[int] = None,
        world: str = "",
        product: str = "",
        spacing: float = 0.0,
    ):
        import mujoco
        import ovrtx
        import torch
        from ovrtx import PrimMode, RendererConfig, Semantic
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

        from robokit.sim import mjcf_scene

        mjm, n = sim.mjm, sim.nworld
        self.sim, self.size, self.device = sim, (height, width), torch.device(wp.device_to_torch(sim.device))
        usd = usd or mjcf_scene.to_usd(mjm, pictures=True)  # its flexes: drawn here
        # the USD's rigid bodies, each the MuJoCo body of its name (the converter keeps an encoded name as display name)
        stage = Usd.Stage.Open(usd)
        root = stage.GetDefaultPrim().GetPath()
        paths, ids = [], []
        for prim in Usd.PrimRange(stage.GetDefaultPrim()):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                name = prim.GetDisplayName() or prim.GetName()
                body = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, name)
                if body < 0:  # a model loaded from this USD (`usd_scene.load`) names it by its prim path
                    body = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, str(prim.GetPath()).replace("/", "_"))
                unnamed = re.fullmatch(r"body(\d+)", name)
                if body < 0 and unnamed and int(unnamed[1]) < mjm.nbody and not mjm.body(int(unnamed[1])).name:
                    body = int(unnamed[1])
                if body < 0:
                    raise ValueError(f"{prim.GetPath()} ({name!r}) is not a body of the sim's model")
                paths.append(str(prim.GetPath().MakeRelativePath(root)))
                ids.append(body)
        lit = any(prim.HasAPI(UsdLux.LightAPI) for prim in stage.Traverse())
        cam = mjm.camera(camera).id if isinstance(camera, (str, int)) else None
        fovy = float(mjm.cam_fovy[cam]) if cam is not None else fovy
        gpu = self.device.index or 0
        config = RendererConfig(
            active_cuda_gpus=str(gpu),
            log_level="error",
            read_gpu_transforms=True,
            suppress_deprecation_warnings=True,
            texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS,
        )
        # PhysX's schemas, if it can run, before ovrtx reads any: else a later PhysX sim drops `newton:*` values
        if all(importlib.util.find_spec(m) for m in ("ovphysx", "newton_usd_schemas")):
            import ovphysx
            import ovstage
            from ovphysx.samples.python_samples.schema_support import physx_schema_paths

            ovstage.population.register_usd_schemas(
                [*map(str, physx_schema_paths()), str(ovphysx.newton_schema_root())]
            )
        self.renderer = renderer = ovrtx.Renderer(config)
        focal = 0.5 * height / width / math.tan(math.radians(fovy) / 2)  # of a horizontal aperture 1
        lights = world if lit or world else _LIGHTS_USDA
        world = Usd.Stage.CreateInMemory()
        world.GetRootLayer().ImportFromString(
            _WORLD_USDA.format(usd=usd, focal=focal, aspect=height / width, lights=lights)
        )
        flexes = []  # each flex in each world: a mesh (curves for a cable) of its vertices at each picture
        for f in range(mjm.nflex):
            dim, path, rgba = int(mjm.flex_dim[f]), f"/World/envs/env_0/robokit_flex{f}", mjm.flex_rgba[f]
            if dim == 1:  # its segments, each a curve as wide as the flex
                index = mjm.flex_elem[mjm.flex_elemdataadr[f] : mjm.flex_elemdataadr[f] + 2 * mjm.flex_elemnum[f]]
                shape = UsdGeom.BasisCurves.Define(world, path)
                shape.CreateTypeAttr(UsdGeom.Tokens.linear)
                shape.CreateCurveVertexCountsAttr([2] * int(mjm.flex_elemnum[f]))
                shape.CreateWidthsAttr([2 * float(mjm.flex_radius[f])])
                shape.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            else:  # its triangles: a cloth's elements, a solid's surface
                faces = mjm.flex_elem[mjm.flex_elemdataadr[f] : mjm.flex_elemdataadr[f] + 3 * mjm.flex_elemnum[f]]
                if dim == 3:
                    adr = mjm.flex_shelldataadr[f]
                    faces = mjm.flex_shell[adr : adr + 3 * mjm.flex_shellnum[f]]
                index = np.arange(mjm.flex_vertnum[f])
                shape = UsdGeom.Mesh.Define(world, path)
                shape.CreateFaceVertexCountsAttr([3] * (len(faces) // 3))
                shape.CreateFaceVertexIndicesAttr(faces.tolist())
                shape.CreateDoubleSidedAttr(True)
            shape.CreatePointsAttr(np.zeros((len(index), 3), np.float32))
            material = UsdShade.Material.Define(world, path + "_material")
            shader = UsdShade.Shader.Define(world, path + "_material/surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, rgba[:3])))
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
            flexes.append((path.rsplit("/", 1)[1], torch.as_tensor(mjm.flex_vertadr[f] + index, device=self.device)))
        shown = _groups(mjm)[-1] > 2  # the converter makes geom groups 3-5 guides, which RTX doesn't draw
        for prim in world.Traverse():  # clones of instanced materials take wrong ones
            prim.SetInstanceable(False)
            purpose = UsdGeom.Imageable(prim).GetPurposeAttr() if prim.IsA(UsdGeom.Imageable) else None
            if shown and purpose and purpose.Get() == UsdGeom.Tokens.guide:
                purpose.Set(UsdGeom.Tokens.default_)
        renderer.open_usd_from_string(world.Flatten().ExportToString())
        self.pictured = k = n if pictured is None else pictured
        cols = math.ceil(math.sqrt(k))
        rows = math.ceil(k / cols)
        self.tiles = (rows, cols)
        variables = "</Render/Vars/LdrColor>, </Render/Vars/Depth>" if depth else "</Render/Vars/LdrColor>"
        product = _RENDER_USDA.format(
            gpu=gpu, vars=variables, width=cols * width, height=rows * height, product=product
        )
        renderer.add_usd_reference_from_string(product, "/Render")
        worlds = [f"/World/envs/env_{i}" for i in range(n)]
        cameras = [f"{w}/camera" for w in worlds]
        if n > 1:
            renderer.clone_usd(worlds[0], worlds[1:])
        tokens = [f"env_{i}" for i in range(n)]  # each camera sees its own world
        renderer.write_attribute(worlds, "primvars:omni:scenePartition", tokens, semantic=Semantic.TOKEN_STRING)
        renderer.write_attribute(cameras, "omni:scenePartition", tokens, semantic=Semantic.TOKEN_STRING)
        # world geoms posed at each render (tasks move their targets), primitives scaled to each world's size
        sizes = wp.to_torch(sim.model.geom_size).cpu().numpy()  # (nworld or 1, ngeom, 3)
        axes = {2: [0, 0, 0], 3: [0, 0, 1], 4: [0, 1, 2], 5: [0, 0, 1], 6: [0, 1, 2]}  # sphere, capsule, ..., box
        scaled, T_body_geom, posed, posed_ids, T_base = [], [], [], [], []
        for prim in stage.Traverse():
            name = prim.GetDisplayName() or prim.GetName()
            g = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)
            unnamed = re.fullmatch(r"geom(\d+)", name)  # the converter's name for an unnamed geom
            if g < 0 and unnamed and int(unnamed[1]) < mjm.ngeom and not mjm.geom(int(unnamed[1])).name:
                g = int(unnamed[1])
            if g < 0 or not prim.IsA(UsdGeom.Gprim):
                continue
            a = axes.get(int(mjm.geom_type[g]))
            scale = np.broadcast_to(sizes[:, g, a] / mjm.geom_size[g, a] if a else np.ones(3), (n, 3))
            hidden = mjm.geom_rgba[g, 3] == 0  # MuJoCo draws no fully transparent geom: RTX draws it at zero size
            scale = np.zeros((n, 3)) if hidden else scale
            T = np.tile(np.array(UsdGeom.Xformable(prim).GetLocalTransformation()), (n, 1, 1))  # row vectors
            if mjm.geom_bodyid[g] == 0:  # the prim's own shape (its scale), less its pose: posed at each render
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, mjm.geom_quat[g])
                P = np.eye(4)
                P[:3, :3], P[3, :3] = R.reshape(3, 3).T, mjm.geom_pos[g]
                T = T @ np.linalg.inv(P)
            T[:, :3] *= scale[:, :, None]  # scaled in the geom's own axes, before its pose
            if mjm.geom_bodyid[g] == 0:
                posed.append(str(prim.GetPath().MakeRelativePath(root)))
                posed_ids.append(g)
                T_base.append(T)
            elif np.ptp(scale, 0).any() or hidden:
                scaled.append(str(prim.GetPath().MakeRelativePath(root)))
                T_body_geom.append(T)
        if scaled:
            renderer.write_attribute(
                [f"{w}/{path}" for w in worlds for path in scaled],
                "omni:xform",
                np.stack(T_body_geom, 1).reshape(-1, 4, 4),
                semantic=Semantic.XFORM_MAT4x4,
                prim_mode=PrimMode.MUST_EXIST,
            )
        renderer.write_array_attribute(prim_paths=["/Render/Tiled"], attribute_name="camera", tensors=[cameras[:k]])
        rows, cols = math.ceil(n / math.sqrt(n)), math.ceil(n / math.ceil(n / math.sqrt(n)))  # a square grid
        i, j = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        origins = (
            np.stack([-(i.ravel()[:n] - (rows - 1) / 2), j.ravel()[:n] - (cols - 1) / 2, np.zeros(n)], 1) * spacing
        )
        xforms = np.tile(np.eye(4), (n, 1, 1))
        xforms[:, 3, :3] = origins
        renderer.write_attribute(
            worlds, "omni:xform", xforms, semantic=Semantic.XFORM_MAT4x4, prim_mode=PrimMode.MUST_EXIST
        )
        self.origins = torch.as_tensor(origins, device=self.device)
        bodies = [f"{w}/{path}" for w in worlds for path in paths]
        statics = [f"{w}/{path}" for w in worlds for path in posed]
        bindings = []
        for prims in (
            (bodies, cameras, statics) if posed else (bodies, cameras)
        ):  # world transforms, whatever their parents'
            renderer.write_attribute(prims, "omni:resetXformStack", np.full(len(prims), True))
            bindings.append(
                renderer.bind_attribute(
                    prim_paths=prims,
                    attribute_name="omni:xform",
                    semantic=Semantic.XFORM_MAT4x4,
                    prim_mode=PrimMode.EXISTING_ONLY,
                )
            )
        self.bindings, self.bodies, self.camera = bindings, torch.tensor(ids, device=self.device), cam
        self.flexes, self.flex_points, self.flex_binding = flexes, [], None
        if flexes:
            self.flex_binding = renderer.bind_array_attribute(
                prim_paths=[f"{w}/{name}" for w in worlds for name, _ in flexes], attribute_name="points",
                dtype="float32", shape=(3,),
            )  # fmt: skip
        self.geoms = torch.tensor(posed_ids, dtype=torch.long, device=self.device)
        planes = [mjm.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE for g in posed_ids]
        self.planes = torch.tensor(planes, dtype=torch.bool, device=self.device)
        self.T_base = torch.as_tensor(np.stack(T_base, 1) if posed else np.zeros((n, 0, 4, 4)), device=self.device)
        self.T_world_geom = self.T_base.clone()
        # row-vector transforms, as ovrtx reads them: the rotation transposed, the translation in the last row
        self.T_world_body = torch.zeros((n, len(ids), 4, 4), dtype=torch.float64, device=self.device)
        self.T_world_cam = torch.zeros((n, 4, 4), dtype=torch.float64, device=self.device)
        self.T_world_body[..., 3, 3] = self.T_world_cam[:, 3, 3] = 1.0
        self._T_cam = self.T_world_cam.clone()  # at the world's origin
        if cam is None:
            t_world_cam, R_world_cam = _world_cam(camera, n)
            self.T_world_cam[:, :3, :3] = torch.as_tensor(R_world_cam.transpose(0, 2, 1), device=self.device)
            self.T_world_cam[:, 3, :3] = torch.as_tensor(t_world_cam, device=self.device)
        self.depth: Optional[torch.Tensor] = None
        if depth:
            self.depth = torch.full((n, height, width), torch.inf, device=self.device)  # unpictured worlds: nothing
        self.segmentation: Optional[torch.Tensor] = None  # RTX draws no segmentation

    def render(self) -> "torch.Tensor":
        """Every world as it is now, uint8 RGB `(nworld, height, width, 3)`, on torch's current stream."""
        return self.finish(self.start())

    def start(self) -> Any:
        """Queue the picture of every world as it is now; `finish` waits for it, other GPU work may run meanwhile."""
        import ovrtx
        import torch

        from robokit.xform.utils import quaternion_to_matrix

        if self.refresh:
            self.sim.kinematics()
        d, b = self.sim.data, self.bodies
        self.T_world_body[..., :3, :3] = quaternion_to_matrix(wp.to_torch(d.xquat)[:, b]).transpose(-1, -2)
        self.T_world_body[..., 3, :3] = wp.to_torch(d.xpos)[:, b] + self.origins[:, None]
        if self.camera is not None:
            self.T_world_cam[:, :3, :3] = wp.to_torch(d.cam_xmat)[:, self.camera].transpose(-1, -2)
            self.T_world_cam[:, 3, :3] = wp.to_torch(d.cam_xpos)[:, self.camera]
        self._T_cam.copy_(self.T_world_cam)
        self._T_cam[:, 3, :3] += self.origins
        if len(self.geoms):  # world geoms where each world's data has them
            P = torch.zeros_like(self.T_base)
            P[..., :3, :3] = quaternion_to_matrix(wp.to_torch(d.geom_xquat)[:, self.geoms]).transpose(-1, -2)
            P[..., 3, :3] = wp.to_torch(d.geom_xpos)[:, self.geoms] + self.origins[:, None]
            P[..., 3, 3] = 1.0
            torch.matmul(self.T_base, P, out=self.T_world_geom)
            to_cam = self._T_cam[:, None, 3, :3] - P[..., 3, :3]
            shown = ((to_cam * P[..., 2, :3]).sum(-1) > 0) | ~self.planes  # MuJoCo shows a plane from its +z side only
            self.T_world_geom[..., :3, :3] *= shown[..., None, None]
        stream = torch.cuda.current_stream(self.device).cuda_stream or 1  # 1: DLPack's legacy default stream
        Ts = (self.T_world_body.view(-1, 4, 4), self._T_cam, self.T_world_geom.view(-1, 4, 4))
        for binding, T in zip(self.bindings, Ts):
            binding.write(T, data_access=ovrtx.DataAccess.ASYNC, cuda_stream=stream)  # ovrtx reads them later
        if self.flex_binding is not None:  # each world's flex vertices, in its frame; held until ovrtx reads them
            xpos = wp.to_torch(d.flexvert_xpos).float()
            self.flex_points = [xpos[w, index].contiguous() for w in range(self.sim.nworld) for _, index in self.flexes]
            self.flex_binding.write(self.flex_points, data_access=ovrtx.DataAccess.ASYNC, cuda_stream=stream)
        return self.renderer.step_async(render_products={"/Render/Tiled"}, delta_time=1.0 / 60)

    def finish(self, pending: Any) -> "torch.Tensor":
        """The pictures of a `start`, uint8 RGB `(nworld, height, width, 3)`."""
        import ovrtx
        import torch

        outputs = pending.wait().fetch()  # held until unmapped
        stream = torch.cuda.current_stream(self.device).cuda_stream or 1
        (rows, cols), (height, width), n, k = self.tiles, self.size, self.sim.nworld, self.pictured
        rgb = torch.zeros((n, height, width, 3), dtype=torch.uint8, device=self.device)
        for path, var in outputs["/Render/Tiled"].frames[0].render_vars.items():
            mapping, colour = var.map(device=ovrtx.Device.CUDA), path.endswith("LdrColor")
            pixels = torch.from_dlpack(mapping)
            pixels = pixels.view(torch.uint8) if colour else pixels  # RGBA bytes
            tiles = pixels.reshape(rows, height, cols, width, -1).transpose(1, 2).flatten(0, 1)
            if colour:
                rgb[:k] = tiles[:k, ..., :3]
            elif self.depth is not None:
                self.depth[:k] = tiles[:k, ..., 0].nan_to_num(torch.inf, torch.inf, torch.inf)
            mapping.unmap(stream=stream)  # ovrtx reuses the buffer after the copy
        return rgb

    def close(self):
        """Release the RTX renderer, its transform bindings first."""
        for binding in self.bindings + ([self.flex_binding] if self.flex_binding is not None else []):
            binding.unbind()
        self.renderer.destroy()


RENDERERS: Dict[str, Type[Any]] = {"mujoco": MujocoRenderer, "ovrtx": OvrtxRenderer, "gl": GLRenderer}
"""Each renderer by name: its class, built as `cls(sim, camera, width, height, **options)`."""


def overview(sim: "Sim") -> Tuple[float, ...]:
    """A pose camera `T_world_cam` on world 0's moving bodies, from above and to the side, as each world's view.

    Example:
        >>> # xdoctest: +REQUIRES(module:mujoco_warp)
        >>> import mujoco
        >>> from robokit.sim import build_sim
        >>> xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        >>> T_world_cam = overview(build_sim(mujoco.MjModel.from_xml_string(xml), "mjwarp", 2, device="cpu"))
        >>> len(T_world_cam), [round(x, 3) for x in T_world_cam[:3]]  # 0.3 m off the ball on each axis but z
        (7, [0.3, -0.3, 1.21])
    """
    import mujoco

    mjm = sim.mjm
    moving = [b for b in range(1, mjm.nbody) if mjm.body_weldid[b] != 0] or list(range(1, mjm.nbody))
    points = sim.data.xpos.numpy()[0][moving] if moving else np.zeros((1, 3))
    center = points.mean(0)
    extent = min(max(float(np.linalg.norm(points - center, axis=1).max()), 0.15), 1.0)
    t_world_cam = center + 2.0 * extent * np.array([1.0, -1.0, 0.7])
    z = (t_world_cam - center) / np.linalg.norm(t_world_cam - center)  # the camera looks along -z
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    q_wxyz = np.zeros(4)
    mujoco.mju_mat2Quat(q_wxyz, np.stack([x, np.cross(z, x), z], 1).ravel())
    return (*t_world_cam.tolist(), *q_wxyz.tolist())


@dataclass(frozen=True)
class RenderConfig:
    """A camera in every world: `EnvConfig.cameras` and `EnvConfig.render` hold these, `Env` builds them.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_CUDA_DOCS)
        >>> import mujoco
        >>> from robokit.sim import build_sim
        >>> xml = '<mujoco><worldbody><body pos="0 0 1"><freejoint/><geom size=".1" rgba="1 0 0 1"/></body>'
        >>> sim = build_sim(mujoco.MjModel.from_xml_string(xml + "</worldbody></mujoco>"), "mjwarp", 2)
        >>> camera = RenderConfig((0, 0, 2, 1, 0, 0, 0), (32, 24), depth=True).build(sim)  # 1 m above the ball
        >>> rgb = camera.render()
        >>> rgb.shape, rgb[:, 12, 16].argmax(-1).tolist(), rgb[:, 0, 0].tolist()  # the red ball on black
        (torch.Size([2, 24, 32, 3]), [0, 0], [[0, 0, 0], [0, 0, 0]])
        >>> round(float(camera.depth.min()), 2)  # the ball's top, 0.9 m below the camera
        0.9
    """

    camera: Optional[Camera] = None
    """An MJCF camera's name or id, or `T_world_cam` (`Camera`) per world, looking along -z; None: `overview`."""
    size: Tuple[int, int] = (128, 128)
    """Pixels across and down."""
    fovy: float = 45.0
    """A pose camera's vertical field of view (deg); an MJCF camera has its own."""
    depth: bool = False
    """Also fill the renderer's `depth` `(nworld, height, width)`: distance to the image plane (m), `inf` for none."""
    segmentation: bool = False
    """Also fill its `segmentation` `(nworld, height, width, 2)`: object ID and type, -1 for misses (MuJoCo only)."""
    renderer: Optional[str] = None
    """`"mujoco"` (MuJoCo Warp, fast), `"ovrtx"` (RTX path tracing) or `"gl"` (MuJoCo's OpenGL); None: `build`'s."""
    options: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    """Each renderer's own options by its name, e.g. `{"mujoco": {"use_shadows": False}}` or `{"ovrtx": {"usd": p}}`."""

    def build(self, sim: "Sim", renderer: str = "mujoco") -> Any:
        """The camera's renderer (`RENDERERS`) of every world of `sim`, `self.renderer` else `renderer`."""
        from robokit.sim.backends.mujoco_cpu import MujocoCpuSim

        name = self.renderer or renderer
        if name not in RENDERERS:
            raise ValueError(f"unknown renderer {name!r}: one of {sorted(RENDERERS)}")
        if isinstance(sim, MujocoCpuSim) and name != "gl":  # drawn from a MuJoCo Warp copy of its poses, of its model
            import mujoco

            from robokit.sim import build_sim

            model, native = sim.mjm, sim.native
            view_sim = build_sim(model)
            view_sim.set_torch_stream()
            fields = ["xpos", "xquat", "geom_xpos", "geom_xquat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir"]
            fields += [f for f in ("xmat", "geom_xmat") if f in vars(view_sim.data.torch)]  # MuJoCo Warp's before 4.1

            def copy_poses():
                mujoco.mj_kinematics(model, native)
                mujoco.mj_camlight(model, native)
                for key in fields:
                    dest = getattr(view_sim.data.torch, key)
                    dest.copy_(getattr(sim.data.torch, key).reshape_as(dest))

            copy_poses()
            view = replace(self, renderer=name).build(view_sim)
            view.refresh = False

            def render() -> Any:  # on the CPU, as the sim's other data: an observation group may join them
                copy_poses()
                rgb = view.render().cpu()
                images = {"depth": view.depth, "segmentation": view.segmentation}
                camera.__dict__.update({k: v.cpu() for k, v in images.items() if v is not None})
                return rgb

            camera = _With(view, render=render, depth=None, segmentation=None)
            return camera
        options: Dict[str, Any] = {"fovy": self.fovy, "depth": self.depth, **self.options.get(name, {})}
        if self.segmentation:
            options["segmentation"] = True
        camera = overview(sim) if self.camera is None else self.camera
        return RENDERERS[name](sim, camera, *self.size, **options)


__all__ = ["RENDERERS", "Camera", "GLRenderer", "MujocoRenderer", "OvrtxRenderer", "RenderConfig"]
