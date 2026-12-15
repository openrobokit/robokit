# pyright: reportArgumentType=false
"""Offline hand retargeting: whole clips stepped frame by frame through the online solve, windows solved at once."""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import warp as wp

from robokit.helpers.hand_retargeting._kernels import (
    blend_steps_kernel,
    chain_quaternions_kernel,
    smooth_clips_kernel,
    stitch_steps_kernel,
    window_start_kernel,
)
from robokit.helpers.hand_retargeting.config import HandRetargeterOfflineConfig, HandSpec
from robokit.helpers.hand_retargeting.online import HandRetargeterOnline
from robokit.robo import Robot
from robokit.utils.ee_coord_utils import ee_coord_conversion
from robokit.utils.padding_utils import pad_clips, unpad
from robokit.utils.warp_utils import gather, wp_device_type, wp_vec7
from robokit.xform.numpy import (
    inverse_tf_mat,
    matrix_to_quaternion,
    pose7_to_tf_mat,
    quaternion_apply,
    quaternion_invert,
    quaternion_multiply,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
    standardize_quaternion,
    tf_mat_to_pose7,
)


if TYPE_CHECKING:
    from robokit.geom import WarpScene


class HandRetargeterOffline:
    """Retarget padded clips: every clip's windows step through one `HandRetargeterOnline` at once, then smoothed.

    Args:
        config: The per-frame solve (online settings); windows start `context` frames early, at the wrist pose.
        robot: Loaded robot model.
        spec: Ordered semantic point topology.
        scene: Optional world-frame collision scene a `HandContext.SCENE` term reads; without one, such terms sit out.
        device: Warp device. The first CUDA device is used when available.

    Example:
        >>> from robokit.robo.robot_spec import RobotSpec
        >>> from robokit.utils.ee_coord_utils import MANO_RIGHT_HAND_COORD_SPEC as coords
        >>> from robokit.opt.population_solver import PopulationSolverConfig, Stage
        >>> from robokit.opt.lm.optimizer import LMOptimizerConfig
        >>> urdf = '''<robot name="finger"><link name="palm"/><link name="tip"/>
        ... <joint name="finger" type="revolute"><parent link="palm"/><child link="tip"/>
        ... <origin xyz="0 0.03 0"/><axis xyz="0 0 1"/>
        ... <limit lower="0" upper="1" effort="1" velocity="1"/></joint></robot>'''
        >>> robot = Robot(RobotSpec.parse(urdf, load_meshes=False, mesh_dir=None))
        >>> spec = HandSpec(
        ...     True, ("tip", "wrist"), {"tip": "tip", "wrist": "palm"}, (("tip",),), "wrist", ("tip",), coords
        ... )
        >>> config = HandRetargeterOfflineConfig(
        ...     reference_origin="wrist",
        ...     solver=PopulationSolverConfig(stages=[Stage(2, optimizer=LMOptimizerConfig())], cuda_graph_mode="none"),
        ...     window=2,
        ...     context=1,
        ... )
        >>> config.term("positions").weight = {"tip": 24.0, "wrist": 0.1}
        >>> solver = HandRetargeterOffline(config, robot, spec, device="cpu")
        >>> points = np.tile(np.array([[1, 2.03, 3], [1, 2, 3]], dtype=np.float32), (5, 1, 1))
        >>> solver.solve_numpy(points).shape
        (5, 8)
    """

    def __init__(
        self,
        config: HandRetargeterOfflineConfig,
        robot: Robot,
        spec: HandSpec,
        scene: Optional["WarpScene"] = None,
        device: Optional[wp_device_type] = None,
    ) -> None:
        if config.window < 1 or not 0 <= config.context <= config.window or config.sigma < 0:
            raise ValueError("window must be positive, context in [0, window] and sigma non-negative.")
        robot = spec.build_robot(robot)
        self.config, self.robot, self.spec = config, robot, spec
        self.online = HandRetargeterOnline(config, robot, spec, device, scene)
        self.device = self.online.device
        self._shape: Optional[Tuple[int, int]] = None
        self._lengths: Optional[np.ndarray] = None

        # windows start at mid-range (as online's first frame) or the spec's initial joints, the root link at the wrist
        limits = robot.spec.actuated_joint_limits
        joint_index = {name: index for index, name in enumerate(robot.spec.actuated_joint_names)}
        q_init = robot.spec.midrange_q.astype(np.float32, copy=True)
        for name, value in spec.init_q_by_name.items():
            q_init[joint_index[name]] = value
        self._q_init = np.clip(q_init, limits[:, 0], limits[:, 1]).astype(np.float32)
        root_link = robot.spec.link_names.index(spec.target_link_names[spec.root_target_name])
        identity = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
        T_base_root = robot.forward_kinematics_numpy(self._q_init[None], identity[None])[0, root_link]
        T_root_base = tf_mat_to_pose7(inverse_tf_mat(pose7_to_tf_mat(T_base_root.astype(np.float64))))
        self._T_root_base = wp_vec7(*T_root_base.astype(np.float32))
        R_target_root = ee_coord_conversion(spec.root_link_coord_spec, spec.target_coord_spec)
        self._q_wxyz_target_root = wp.vec4(*matrix_to_quaternion(R_target_root).astype(np.float32))
        self._root_index = spec.target_names.index(spec.root_target_name)
        self._joint_limits_wp = wp.from_numpy(limits.astype(np.float32), dtype=wp.float32, device=self.device)
        sigma = config.sigma
        radius = int(np.ceil(3 * sigma))
        taps = np.exp(-0.5 * (np.arange(-radius, radius + 1) / max(sigma, 1e-6)) ** 2)
        self._taps_wp = wp.from_numpy((taps / taps.sum()).astype(np.float32), dtype=wp.float32, device=self.device)

    def warmup(self, batch_size: int, num_frames: int) -> None:
        """Build the windows and the online solve for `(batch_size, num_frames)` clips, all frames valid."""
        if batch_size < 1 or num_frames < 1:
            raise ValueError("batch_size and num_frames must be positive.")
        if self._shape == (batch_size, num_frames):
            return
        self._shape = (batch_size, num_frames)
        self._scales = np.full(batch_size, self.config.target_scale, dtype=np.float32)
        self._scenes_wp = wp.zeros(batch_size * num_frames, dtype=wp.int32, device=self.device)  # each frame's
        self._output_wp = wp.empty(
            (batch_size, num_frames, 7 + self.robot.spec.num_actuated_joints), dtype=wp.float32, device=self.device
        )
        self._packed_wp = wp.empty_like(self._output_wp)
        rows = batch_size * num_frames
        self._points_in = wp.empty((rows, len(self.spec.target_names), 3), dtype=wp.float32, device=self.device)
        self._quats_in = wp.empty((rows, 4), dtype=wp.float32, device=self.device)
        self._lengths = None
        self.set_valid_lengths(np.full(batch_size, num_frames, dtype=np.int32))

    def set_valid_lengths(self, lengths: np.ndarray) -> None:
        """Cut each clip's first `lengths` frames into windows; the rest is padding."""
        if self._shape is None:
            raise RuntimeError("call warmup(batch_size, num_frames) first.")
        batch, frames = self._shape
        lengths = np.asarray(lengths, dtype=np.int64)
        if lengths.shape != (batch,) or np.any((lengths < 1) | (lengths > frames)):
            raise ValueError(f"valid lengths must have shape ({batch},) and lie in [1, {frames}].")
        if self._lengths is not None and np.array_equal(lengths, self._lengths):
            return
        window, context = self.config.window, self.config.context
        cores = np.array([(c, s) for c, n in enumerate(lengths) for s in range(0, n, window)], dtype=np.int64)
        clip, core = cores[:, 0], cores[:, 1]
        first, end = np.maximum(0, core - context), np.minimum(core + window, lengths[clip])
        W, L = len(cores), int((end - first).max())
        # step t solves frame min(first + t, end - 1) of every window
        steps = np.minimum(first[None] + np.arange(L)[:, None], end[None] - 1)
        rows = (clip * frames)[None] + steps
        # each frame comes from the window whose core holds it; padding repeats its clip's last frame
        source = np.zeros((batch * frames, 2), dtype=np.int64)
        blend = []
        for w in range(W):
            f = np.arange(core[w], end[w])
            source[clip[w] * frames + f] = np.stack([f - first[w], np.full(len(f), w)], 1)
            if end[w] == lengths[clip[w]]:
                pad = np.arange(end[w], frames)
                source[clip[w] * frames + pad] = (end[w] - 1 - first[w], w)
            lead = core[w] - first[w]  # lead-in frame k cross-fades in from the previous window's
            blend.extend((clip[w] * frames + first[w] + k, k, w, (k + 1) / (lead + 1)) for k in range(lead))
        blend = np.array(blend, dtype=np.float64).reshape(-1, 4)
        self._source_wp = wp.from_numpy(source.astype(np.int32), dtype=wp.int32, device=self.device)
        self._blend_wp = wp.from_numpy(blend[:, :3].astype(np.int32).reshape(-1, 3), dtype=wp.int32, device=self.device)
        self._alpha_wp = wp.from_numpy(blend[:, 3].astype(np.float32), dtype=wp.float32, device=self.device)
        self._lengths_wp = wp.from_numpy(lengths.astype(np.int32), dtype=wp.int32, device=self.device)
        self._num_windows, self._num_steps, self._window_clip = W, L, clip
        self._rows_wp = wp.from_numpy(rows.astype(np.int32), dtype=wp.int32, device=self.device)
        dof = self.robot.spec.num_actuated_joints
        self._points_wp = wp.empty((W, len(self.spec.target_names), 3), dtype=wp.float32, device=self.device)
        self._quats_wp = wp.empty((W, 4), dtype=wp.float32, device=self.device)
        self._steps_wp = wp.empty((L, W, 7 + dof), dtype=wp.float32, device=self.device)
        self._q_init_wp = wp.from_numpy(np.tile(self._q_init, (W, 1)), dtype=wp.float32, device=self.device)
        identity = np.tile(np.float32([0, 0, 0, 1, 0, 0, 0]), (W, 1))
        self._init_state = self.robot.state(
            q=wp.clone(self._q_init_wp), T_world_base=wp.from_numpy(identity, dtype=wp_vec7, device=self.device)
        )
        self._graph, self._graph_key = None, None
        self.online.warmup(W)
        self.online.set_target_scales(self._scales[clip])
        self._lengths = lengths

    def set_scene_indices(self, indices: np.ndarray) -> None:
        """The scene each warmed clip reads, `(batch,)`, or each frame, `(batch, frames)`: its objects posed then."""
        if self._shape is None:
            raise RuntimeError("call warmup(batch_size, num_frames) first.")
        batch, frames = self._shape
        indices = np.asarray(indices)
        indices = np.repeat(indices[:, None], frames, 1) if indices.shape == (batch,) else indices
        scenes = 1 if self.online.scene is None else self.online.scene.num_scenes
        if indices.shape != (batch, frames) or np.any((indices < 0) | (indices >= scenes)):
            raise ValueError(f"scene indices must have shape ({batch},) or ({batch}, {frames}) and name scenes.")
        self._scenes_wp.assign(indices.astype(np.int32).reshape(-1))

    def set_target_scales(self, scales: np.ndarray) -> None:
        """Set one positive vector-target scale per warmed clip."""
        if self._shape is None:
            raise RuntimeError("call warmup(batch_size, num_frames) first.")
        scales = np.asarray(scales, dtype=np.float32)
        if scales.shape != (self._shape[0],) or not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError(f"target scales must be positive and have shape ({self._shape[0]},).")
        self._scales = scales.copy()
        self.online.set_target_scales(scales[self._window_clip])

    def solve(
        self, target_points: wp.array, root_quat_wxyz: Optional[wp.array] = None, out: Optional[wp.array] = None
    ) -> wp.array:
        """Retarget one padded Warp batch of the warmed shape.

        Args:
            target_points: Float points `(batch, frames, targets, 3)` in `spec.target_names` order.
            root_quat_wxyz: Optional root rotations `(batch, frames, 4)` in the targets' axes; needed by a root term.
            out: Optional packed output `(batch, frames, 7 + dofs)`.

        Returns:
            Packed base poses and joint positions: `out`, or a helper-owned buffer the next call overwrites.
        """
        if self._shape is None:
            raise RuntimeError("call warmup(batch_size, num_frames) first.")
        batch, frames = self._shape
        targets, dof = len(self.spec.target_names), self.robot.spec.num_actuated_joints
        device = self.device
        if (target_points.shape, target_points.dtype, target_points.device) != (
            (batch, frames, targets, 3),
            wp.float32,
            device,
        ):
            raise ValueError(f"target_points must be float32 on {device} with shape {(batch, frames, targets, 3)}.")
        if root_quat_wxyz is not None and (root_quat_wxyz.shape, root_quat_wxyz.device) != ((batch, frames, 4), device):
            raise ValueError(f"root_quat_wxyz must be on {device} with shape {(batch, frames, 4)}.")
        output = self._output_wp if out is None else out
        if (output.shape, output.dtype, output.device) != ((batch, frames, 7 + dof), wp.float32, device):
            raise ValueError(f"out must be float32 on {device} with shape {(batch, frames, 7 + dof)}.")
        wp.copy(self._points_in, target_points.reshape((batch * frames, targets, 3)))
        if root_quat_wxyz is not None:
            wp.copy(self._quats_in, root_quat_wxyz.reshape((batch * frames, 4)))
        quats = root_quat_wxyz is not None
        if not wp.get_device(device).is_cuda:
            self._steps(quats)
        else:  # every step of every window replays as one CUDA graph
            key = (quats, self.robot.spec.sphere_revision)  # (moved spheres: its solver refreshes, uncaptured)
            if self._graph is None or self._graph_key != key:
                self._steps(quats)  # (compiles and allocates before the recording)
                with wp.ScopedCapture(device=device) as capture:
                    self._steps(quats)
                self._graph, self._graph_key = capture.graph, key
            wp.capture_launch(self._graph)
        wp.launch(
            smooth_clips_kernel,
            dim=(batch, frames),
            inputs=[self._packed_wp, self._lengths_wp, self._taps_wp, self._joint_limits_wp],
            outputs=[output],
            device=device,
        )
        return output

    def _steps(self, quats: bool) -> None:
        """Start each window at its first frame's wrist, step every window frame by frame, stitch and cross-fade."""
        batch, frames = cast(Tuple[int, int], self._shape)
        device, dof = self.device, self.robot.spec.num_actuated_joints
        wp.copy(self._init_state.q, self._q_init_wp)
        if self.spec.floating_base:
            wp.launch(
                window_start_kernel,
                dim=self._num_windows,
                inputs=[
                    self._points_in,
                    self._quats_in,
                    int(quats),
                    self._rows_wp[0],
                    self._root_index,
                    self._q_wxyz_target_root,
                    self._T_root_base,
                ],
                outputs=[self._init_state.T_world_base],
                device=device,
            )
        self.online.reset()
        for i, t in enumerate([0] * self.config.start_iters + list(range(self._num_steps))):  # the first converges
            gather(self._points_in, self._rows_wp[t], self._points_wp)
            gather(self._scenes_wp, self._rows_wp[t], self.online._scene_indices_wp)  # each window's frame's scene
            if quats:
                gather(self._quats_in, self._rows_wp[t], self._quats_wp)
            self.online.solve(
                self._points_wp,
                self._init_state if i == 0 else None,
                self._steps_wp[t],
                self._quats_wp if quats else None,
            )
        packed = self._packed_wp.reshape((batch * frames, 7 + dof))
        wp.launch(
            stitch_steps_kernel,
            dim=packed.shape,
            inputs=[self._steps_wp, self._source_wp],
            outputs=[packed],
            device=device,
        )
        if self._alpha_wp.shape[0]:
            wp.launch(
                blend_steps_kernel,
                dim=self._alpha_wp.shape[0],
                inputs=[self._steps_wp, self._blend_wp, self._alpha_wp],
                outputs=[packed],
                device=device,
            )
        wp.launch(chain_quaternions_kernel, dim=batch, inputs=[self._packed_wp, self._lengths_wp], device=device)

    def solve_numpy(
        self,
        target_points: np.ndarray,
        root_quat_wxyz: Optional[np.ndarray] = None,
        valid_lengths: Optional[np.ndarray] = None,
        T_world_object: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """NumPy `solve()` of `(frames, targets, 3)` or `(batch, frames, targets, 3)` points, warmed for their shape.

        Args:
            target_points: The targets in the world.
            root_quat_wxyz: The wrist's world rotation per frame, `(frames, 4)` or `(batch, frames, 4)`.
            valid_lengths: Each clip's frames, `(batch,)`; default: all.
            T_world_object: The scene's object pose per frame, solved in its frame; the base comes back in the world.

        Example:
            >>> from robokit.assets.robots.end_effectors import shadow_hand
            >>> from robokit.helpers.hand_retargeting.presets.shadow import offline, spec
            >>> solver = HandRetargeterOffline(
            ...     offline, Robot.load(str(shadow_hand.URDF_PATH_RIGHT)), spec, device="cpu"
            ... )
            >>> points = np.random.default_rng(0).normal(0.0, 0.05, (4, len(spec.target_names), 3)).astype(np.float32)
            >>> T_world_object = np.tile(np.float32([1.0, 0, 0, 1, 0, 0, 0]), (4, 1))
            >>> quats = np.tile(np.float32([1.0, 0, 0, 0]), (4, 1))
            >>> moved = solver.solve_numpy(points + T_world_object[:, None, :3], quats, T_world_object=T_world_object)
            >>> bool(np.allclose(moved[:, :3] - solver.solve_numpy(points, quats)[:, :3], [1.0, 0, 0], atol=1e-4))
            True
        """
        points = np.asarray(target_points, dtype=np.float32)
        single = points.ndim == 3
        points = points[None] if single else points
        quats = (
            None
            if root_quat_wxyz is None
            else np.asarray(root_quat_wxyz, dtype=np.float32).reshape(*points.shape[:2], 4)
        )
        if T_world_object is not None:  # into each frame's object frame
            T = np.asarray(T_world_object, dtype=np.float32).reshape(*points.shape[:2], 7)
            q_wxyz_object_world = quaternion_invert(T[..., 3:])
            points = quaternion_apply(q_wxyz_object_world[..., None, :], points - T[..., None, :3])
            quats = None if quats is None else quaternion_multiply(q_wxyz_object_world, quats)
        self.warmup(*points.shape[:2])
        self.set_valid_lengths(np.full(points.shape[0], points.shape[1]) if valid_lengths is None else valid_lengths)
        quats_wp = None
        if quats is not None:
            quats_wp = wp.from_numpy(
                np.ascontiguousarray(quats, dtype=np.float32), dtype=wp.float32, device=self.device
            )
        points_wp = wp.from_numpy(np.ascontiguousarray(points, dtype=np.float32), dtype=wp.float32, device=self.device)
        packed = self.solve(points_wp, quats_wp).numpy().copy()
        if T_world_object is not None:  # the base back in the world
            packed[..., :3] = T[..., :3] + quaternion_apply(T[..., 3:], packed[..., :3])
            packed[..., 3:7] = quaternion_multiply(T[..., 3:], packed[..., 3:7])
        return packed[0] if single else packed

    def solve_clips(
        self,
        target_points: Sequence[np.ndarray],
        root_quat_wxyz: Optional[Sequence[np.ndarray]] = None,
        T_world_object: Optional[Sequence[np.ndarray]] = None,
        scene_indices: Optional[Sequence[Union[int, np.ndarray]]] = None,
    ) -> List[np.ndarray]:
        """`solve_numpy()` of clips of any lengths at once, each cut into rows of two windows so padding stays short.

        Args:
            target_points: Each clip's world targets, `(frames, targets, 3)`.
            root_quat_wxyz: Each clip's wrist rotations, `(frames, 4)`.
            T_world_object: Each clip's object poses, `(frames, 7)`, as `solve_numpy()` takes them.
            scene_indices: Each clip's scene of `scene`, or its frames' `(frames,)`; default: scene 0.

        Returns:
            Each clip's packed base poses and joints, `(frames, 7 + dofs)`: its rows joined.

        Example:
            >>> from dataclasses import replace
            >>> from robokit.assets.robots.end_effectors import shadow_hand
            >>> from robokit.helpers.hand_retargeting.presets.shadow import offline, spec
            >>> robot = Robot.load(str(shadow_hand.URDF_PATH_RIGHT))
            >>> solver = HandRetargeterOffline(replace(offline, window=2, context=1), robot, spec, device="cpu")
            >>> rng = np.random.default_rng(0)
            >>> clips = [rng.normal(0.0, 0.05, (n, len(spec.target_names), 3)).astype(np.float32) for n in (5, 2)]
            >>> quats = [np.tile(np.float32([1.0, 0, 0, 0]), (len(clip), 1)) for clip in clips]
            >>> [len(packed) for packed in solver.solve_clips(clips, quats)]  # in rows of 4 frames: 4 + 1, then 2
            [5, 2]
            >>> objects = [np.tile(np.float32([1.0, 0, 0, 1, 0, 0, 0]), (len(clip), 1)) for clip in clips]
            >>> moved = solver.solve_clips([c + o[:, None, :3] for c, o in zip(clips, objects)], quats, objects)
            >>> bool(np.allclose(moved[0][:, :3] - solver.solve_clips(clips, quats)[0][:, :3], [1.0, 0, 0], atol=1e-4))
            True
        """
        if self.config.wrist_sigma > 0:  # the wrist's targets smoothed, its rotations' signs kept continuous first
            r = int(3 * self.config.wrist_sigma)
            taps = np.exp(-0.5 * (np.arange(-r, r + 1) / self.config.wrist_sigma) ** 2)
            smooth = lambda x: np.stack(
                [np.convolve(c, taps / taps.sum(), "valid") for c in np.pad(x, ((r, r), (0, 0)), "edge").T], 1
            )
            target_points = [np.concatenate([smooth(p[:, 0])[:, None], p[:, 1:]], 1) for p in target_points]
            if root_quat_wxyz is not None:
                flips = [np.cumprod(np.r_[1, np.where(np.sum(q[1:] * q[:-1], 1) < 0, -1, 1)]) for q in root_quat_wxyz]
                quats = [smooth(q * f[:, None]) for q, f in zip(root_quat_wxyz, flips)]
                root_quat_wxyz = [q / np.linalg.norm(q, axis=1, keepdims=True) for q in quats]
        rows = 2 * self.config.window
        cuts = [(i, start) for i, clip in enumerate(target_points) for start in range(0, len(clip), rows)]
        owner = np.array([i for i, _ in cuts])
        pad = lambda clips: pad_clips([clips[i][start : start + rows] for i, start in cuts])
        points, lengths = pad(target_points)
        quats = None if root_quat_wxyz is None else pad(root_quat_wxyz)[0]
        objects = None if T_world_object is None else pad(T_world_object)[0]
        self.warmup(*points.shape[:2])
        scenes = [np.zeros(len(p)) for p in target_points] if scene_indices is None else scene_indices
        self.set_scene_indices(np.rint(pad([np.broadcast_to(s, (len(p),)) for s, p in zip(scenes, target_points)])[0]))
        packed = unpad(self.solve_numpy(points, quats, lengths, objects), lengths)
        return [np.concatenate([packed[r] for r in np.flatnonzero(owner == i)]) for i in range(len(target_points))]

    METRICS = ("joint_acc", "joint_jerk", "wrist_acc", "wrist_jerk", "tip_acc", "tip_jerk", "obj_acc", "obj_jerk",
               "obj_ang_acc", "obj_ang_jerk", "palm_ang_acc", "palm_ang_jerk", "link_acc", "link_jerk")  # fmt: skip
    """`compute_metrics`' smoothness keys."""

    @staticmethod
    def compute_metrics(
        model: Any,
        qpos: np.ndarray,
        dt: float,
        palm: str = "right_palm",
        tips: Sequence[str] = (),
        targets: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        reference: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """A hand motion's metrics: its smoothness and contacts; its errors to targets or a reference, if given.

        Args:
            model: The scene's `mujoco.MjModel`: a hand on base joints, objects on free joints (`hoi_tracking`'s).
            qpos: (frames, nq) its states `dt` apart, such as a rollout's at its reference's frame rate.
            dt: The frames' interval (s).
            palm: The palm's site; joints on its body and above it (the base) are not the fingers'.
            tips: The fingertips' sites; empty: those named `<palm's side>_<finger>_tip` (SPIDER's scenes').
            targets: The palm's wrist poses `(frames, 7)` and the tips' points `(frames, len(tips), 3)` to follow.
            reference: The objects' reference states `(frames, nq)`, as SPIDER scores its rollouts (paper, A.1).

        Returns:
            joint_acc, joint_jerk: The finger joints' (rad/s^2, rad/s^3), the norm over joints.
            wrist_acc, wrist_jerk: The palm site's in 3D (m/s^2, m/s^3).
            tip_acc, tip_jerk: Each tip site's in 3D, averaged.
            obj_acc, obj_jerk: Each free body's position's, averaged.
            obj_ang_acc, obj_ang_jerk: Its world angular velocity's rates (rad/s^2, rad/s^3).
            palm_ang_acc, palm_ang_jerk: The palm's world angular velocity's rates: its turns.
            link_acc, link_jerk: Each moving hand body's origin's in 3D, averaged: the palm's turns move them too.
            penetration_mm: The deepest hand-object overlap of a frame, averaged; penetration_pct: frames past 5 mm.
            self_collision_pct: Frames with two hand geoms 1 mm into each other (pairs overlapping at `qpos0` skipped).
            joint_limit_pct: Finger joints past their ranges, % of frames and joints.
            wrist_pos_cm, wrist_rot_deg, tip_cm: With `targets`, the palm's and the tips' mean errors.
            frames, obj_pos_err, obj_quat_err: With `reference`, the frames, the objects' mean errors (m, rad).
            add_auc10, success: The position errors' AUC over 0-10 cm; both errors within 10 cm and 0.5 rad.

        Example:
            >>> import mujoco
            >>> model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
            ...   <body><joint type="slide"/><geom size="0.01"/><site name="right_palm"/>
            ...     <body><joint range="-90 90"/><geom size="0.01"/>
            ...       <site name="right_index_tip" pos="0 0 0.1"/></body></body>
            ...   <body><freejoint/><geom size="0.02"/></body></worldbody></mujoco>''')
            >>> t = 0.1 * np.arange(10)
            >>> qpos = np.c_[t**2 / 2, t, np.zeros((10, 3)), np.cos(t / 2), np.sin(t / 2), np.zeros((10, 2))]
            >>> metrics = HandRetargeterOffline.compute_metrics(model, qpos, 0.1, reference=qpos)
            >>> {
            ...     k: round(v, 3) for k, v in metrics.items() if k in HandRetargeterOffline.METRICS
            ... }  # doctest: +NORMALIZE_WHITESPACE
            {'joint_acc': 0.0, 'joint_jerk': 0.0, 'wrist_acc': 1.0, 'wrist_jerk': 0.0, 'tip_acc': 1.0, 'tip_jerk': 0.0,
             'obj_acc': 0.0, 'obj_jerk': 0.0, 'obj_ang_acc': 0.0, 'obj_ang_jerk': 0.0, 'palm_ang_acc': 0.0,
             'palm_ang_jerk': 0.0, 'link_acc': 1.0, 'link_jerk': 0.0}
            >>> metrics["obj_pos_err"], metrics["add_auc10"], metrics["success"], metrics["joint_limit_pct"]
            (0.0, 1.0, True, 0.0)
        """
        from robokit.sim import build_sim

        side, all_sites = palm.split("_", maxsplit=1)[0], {model.site(i).name for i in range(model.nsite)}
        digits = ("thumb", "index", "middle", "ring", "pinky")
        names = list(tips) or [f"{side}_{f}_tip" for f in digits if f"{side}_{f}_tip" in all_sites]
        sites = [model.site(palm).id] + [model.site(n).id for n in names]
        base, b = set(), int(model.site_bodyid[sites[0]])
        while b:  # the palm's body and those above it
            base.add(b)
            b = int(model.body_parentid[b])
        free, joints = 0, range(model.njnt)  # mjJNT_FREE
        free_roots = {int(model.body_rootid[model.jnt_bodyid[j]]) for j in joints if model.jnt_type[j] == free}
        finger_joints = [j for j in joints if model.jnt_type[j] != free and model.jnt_bodyid[j] not in base
                         and model.body_rootid[model.jnt_bodyid[j]] not in free_roots]  # not an object's joint  # fmt: skip
        fingers = model.jnt_qposadr[finger_joints]
        objects = [model.jnt_qposadr[j] for j in joints if model.jnt_type[j] == free]
        moves = np.zeros(model.nbody, bool)  # bodies on joints: parents come first
        for b in range(1, model.nbody):
            moves[b] = model.body_jntnum[b] > 0 or moves[model.body_parentid[b]]
        links = [b for b in range(1, model.nbody) if moves[b] and model.body_rootid[b] not in free_roots]
        hand = np.isin(model.geom_bodyid, links)  # a geom on the hand, and one on an object
        on_object = np.isin(model.body_rootid[model.geom_bodyid], list(free_roots))
        sim = build_sim(model, "mujoco", 1, cpu_state=True)
        d = sim.data
        contacts = lambda c: [(int(g1), int(g2), float(dist)) for (g1, g2), dist in zip(c["geom"], c["dist"])]
        sim.forward()  # the scene's own overlaps at rest
        overlap0 = {(g1, g2) for g1, g2, dist in contacts(sim.contacts()) if dist < -1e-3}
        x, palm_quat, palm_mat, pen, selfc = [], [], [], [], []
        for q in qpos:
            d.qpos.assign(np.asarray(q, np.float64)[None])
            sim.forward()
            x.append(np.r_[d.site_xpos.numpy()[0, sites], d.xpos.numpy()[0, links]])
            palm_quat.append(d.xquat.numpy()[0, int(model.site_bodyid[sites[0]])].copy())  # not a view
            palm_mat.append(d.site_xmat.numpy()[0, sites[0]].reshape(3, 3).copy())
            pairs = contacts(sim.contacts())
            pen.append(
                max(
                    [0.0]
                    + [-dist for g1, g2, dist in pairs if hand[g1] != hand[g2] and (on_object[g1] or on_object[g2])]
                )
            )
            selfc.append(
                any(dist < -1e-3 and hand[g1] and hand[g2] and (g1, g2) not in overlap0 for g1, g2, dist in pairs)
            )
        x, n = np.array(x), len(sites)
        p = np.stack([qpos[:, a : a + 3] for a in objects], 1)
        quat = np.stack(
            [qpos[:, a + 3 : a + 7] for a in objects] + [np.array(palm_quat)], 1
        )  # the objects', the palm's
        turn = standardize_quaternion(
            quaternion_multiply(quat[1:], quaternion_invert(quat[:-1]))
        )  # each frame's, world
        omega = quaternion_to_axis_angle(turn) / dt
        rate = lambda v, k: float(
            np.linalg.norm(np.diff(v, k, axis=0), axis=-1).mean() / dt**k
        )  # the k-th derivative's
        limited = [j for j in finger_joints if model.jnt_limited[j]]
        lo, hi = model.jnt_range[limited].T
        q_limited = qpos[:, model.jnt_qposadr[limited]]
        out = {"joint_acc": rate(qpos[:, fingers], 2), "joint_jerk": rate(qpos[:, fingers], 3),
               "wrist_acc": rate(x[:, 0], 2), "wrist_jerk": rate(x[:, 0], 3), "tip_acc": rate(x[:, 1:n], 2),
               "tip_jerk": rate(x[:, 1:n], 3), "obj_acc": rate(p, 2), "obj_jerk": rate(p, 3),
               "obj_ang_acc": rate(omega[:, :-1], 1), "obj_ang_jerk": rate(omega[:, :-1], 2),
               "palm_ang_acc": rate(omega[:, -1], 1), "palm_ang_jerk": rate(omega[:, -1], 2),
               "link_acc": rate(x[:, n:], 2), "link_jerk": rate(x[:, n:], 3),
               "penetration_mm": 1000 * float(np.mean(pen)), "penetration_pct": 100 * float(np.mean(np.array(pen) > 0.005)),
               "self_collision_pct": 100 * float(np.mean(selfc)),
               "joint_limit_pct": 100 * float(np.mean((q_limited < lo - 1e-3) | (q_limited > hi + 1e-3)))}  # fmt: skip
        if targets is not None:
            wrist, points = targets
            relative = matrix_to_quaternion(np.swapaxes(quaternion_to_matrix(wrist[:, 3:]), 1, 2) @ np.array(palm_mat))
            out.update({"wrist_pos_cm": 100 * float(np.linalg.norm(x[:, 0] - wrist[:, :3], axis=1).mean()),
                        "wrist_rot_deg": float(np.degrees(np.mean(2 * np.arctan2(np.linalg.norm(relative[:, 1:], axis=1),
                                                                                   np.abs(relative[:, 0]))))),
                        "tip_cm": 100 * float(np.linalg.norm(x[:, 1:n] - points, axis=2).mean())})  # fmt: skip
        if reference is not None:
            m = min(len(qpos), len(reference))
            err = np.mean([np.linalg.norm(qpos[:m, a : a + 3] - reference[:m, a : a + 3], axis=1) for a in objects], 0)
            q, rq = (
                np.stack([qpos[:m, a + 3 : a + 7] for a in objects]),
                np.stack([reference[:m, a + 3 : a + 7] for a in objects]),
            )
            w = (q * rq).sum(-1)  # the angle of conj(rq) * q, wrapped to [0, pi]
            v = rq[..., :1] * q[..., 1:] - q[..., :1] * rq[..., 1:] - np.cross(rq[..., 1:], q[..., 1:])
            angle = 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), w)
            rot = float(np.abs(np.where(angle > np.pi, angle - 2.0 * np.pi, angle)).mean())
            # the share of frames within each threshold over 0-10 cm, its trapezoid integral on [0, 1] (SPIDER's)
            hit, grid = (err[:, None] <= np.linspace(0, 0.1, 100)).mean(0), np.linspace(0, 1, 100)
            pos = float(err.mean())
            out.update({"frames": m, "obj_pos_err": pos, "obj_quat_err": rot,
                        "add_auc10": float((np.diff(grid) * (hit[1:] + hit[:-1]) / 2.0).sum()),
                        "success": pos <= 0.1 and rot <= 0.5})  # fmt: skip
        return out


__all__ = ["HandRetargeterOffline"]
