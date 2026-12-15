# pyright: reportArgumentType=false, reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false, reportOperatorIssue=false
"""Plan timing: the optimizer's constant step per trajectory, and the returned plan's own time per timestep."""

from dataclasses import dataclass
from typing import Optional, Tuple

import warp as wp

from robokit.opt.var_values import Var
from robokit.types import ArrayLike
from robokit.utils.warp_utils import row_sync, warp_max, wp_device_type


@dataclass
class RetimeConfig:
    """How a trajectory's steps are set under the velocity, acceleration and jerk limits: one constant, or each own."""

    speed_scale: float = 0.95
    """Fraction of the fastest speed the limits allow: 1 runs at the limits, 0.5 at half speed."""
    minimum_dt: float = 0.02
    """Shortest step (s) a retime returns; a returned plan's every step."""
    max_dt: float = 0.0
    """>0: longest step (s) a retime returns; 0 caps it at the planning step."""
    max_step_ratio: float = 1.1
    """A returned plan's steps: the most one step outgrows its neighbor, so speeds change smoothly."""
    virtual_hold_frames: int = 0
    """>0: still frames held at both ends, so 5-point derivatives ramp paths from and to rest; `retime` always holds."""


@wp.func
def _held_stencils(q: wp.array3d(dtype=wp.float32), row: int, frame: int, dof: int) -> wp.vec3:
    """A frame's 5-point |velocity|, |acceleration| and |jerk| at a unit step, held copies past both ends."""
    last = q.shape[1] - 1
    m2 = q[row, wp.max(frame - 2, 0), dof]
    m1 = q[row, wp.max(frame - 1, 0), dof]
    p1 = q[row, wp.min(frame + 1, last), dof]
    p2 = q[row, wp.min(frame + 2, last), dof]
    return wp.vec3(
        wp.abs(m2 - 8.0 * m1 + 8.0 * p1 - p2) / 12.0,
        wp.abs(-m2 + 16.0 * m1 - 30.0 * q[row, frame, dof] + 16.0 * p1 - p2) / 12.0,
        wp.abs(-0.5 * m2 + m1 - p1 + 0.5 * p2),
    )


@wp.func
def _constant_step(
    q: wp.array3d(dtype=wp.float32),
    batch: int,
    velocity_limits: wp.array1d(dtype=wp.float32),
    dt: float,
    speed_scale: float,
    minimum_dt: float,
    max_dt: float,
    accel_limit: float,
    jerk_limit: float,
    hold_frames: int,
    lane: int,  # the lanes of a CUDA warp share the (frame, dof) pairs; one lane on CPU
    lanes: int,
) -> float:
    num_frames, num_dofs = q.shape[1], q.shape[2]
    velocity_dt = float(0.0)
    acceleration = float(0.0)
    jerk = float(0.0)
    if hold_frames > 0:
        # every frame, reading held copies past both ends, with 5-point derivatives
        for pair in range(lane, num_frames * num_dofs, lanes):
            frame, dof = pair // num_dofs, pair % num_dofs
            stencils = _held_stencils(q, batch, frame, dof)
            velocity_dt = wp.max(velocity_dt, stencils[0] / wp.max(velocity_limits[dof], 1.0e-8))
            acceleration = wp.max(acceleration, stencils[1])
            jerk = wp.max(jerk, stencils[2])
    else:
        for pair in range(lane, (num_frames - 1) * num_dofs, lanes):
            frame, dof = pair // num_dofs, pair % num_dofs
            diff = wp.abs(q[batch, frame + 1, dof] - q[batch, frame, dof])
            velocity_dt = wp.max(velocity_dt, diff / wp.max(velocity_limits[dof], 1.0e-8))
            if frame + 2 < num_frames:
                d2 = (q[batch, frame + 2, dof] - q[batch, frame + 1, dof]) - (
                    q[batch, frame + 1, dof] - q[batch, frame, dof]
                )
                acceleration = wp.max(acceleration, wp.abs(d2))
            if frame + 3 < num_frames:
                d0 = q[batch, frame + 1, dof] - q[batch, frame, dof]
                d1 = q[batch, frame + 2, dof] - q[batch, frame + 1, dof]
                d3 = q[batch, frame + 3, dof] - q[batch, frame + 2, dof]
                jerk = wp.max(jerk, wp.abs(d3 - 2.0 * d1 + d0))
    velocity_dt = warp_max(velocity_dt)
    acceleration = warp_max(acceleration)
    jerk = warp_max(jerk)
    acceleration_dt = wp.sqrt(acceleration / (accel_limit + 1.0e-8))
    jerk_dt = wp.pow(jerk / (jerk_limit + 1.0e-8), 1.0 / 3.0)
    ceiling = dt
    if max_dt > 0.0:
        ceiling = max_dt
    # 1.0001: stay strictly under the limits despite float rounding
    return wp.clamp(wp.max(wp.max(velocity_dt, acceleration_dt), jerk_dt) / speed_scale * 1.0001, minimum_dt, ceiling)


@wp.kernel
def _constant_step_kernel(
    q: wp.array3d(dtype=wp.float32),
    velocity_limits: wp.array1d(dtype=wp.float32),
    dt: float,
    speed_scale: float,
    minimum_dt: float,
    max_dt: float,
    accel_limit: float,
    jerk_limit: float,
    hold_frames: int,
    lanes: int,  # threads per trajectory: a CUDA warp's 32, or 1 on CPU
    step: wp.array1d(dtype=wp.float32),
):
    tid = wp.tid()
    batch, lane = tid // lanes, tid % lanes
    step_dt = _constant_step(
        q,
        batch,
        velocity_limits,
        dt,
        speed_scale,
        minimum_dt,
        max_dt,
        accel_limit,
        jerk_limit,
        hold_frames,
        lane,
        lanes,
    )
    if lane == 0:
        step[batch] = step_dt


@wp.kernel
def _fastest_feasible_step_kernel(
    q: wp.array3d(dtype=wp.float32),
    scores: wp.array1d(dtype=wp.float32),
    velocity_limits: wp.array1d(dtype=wp.float32),
    dt: float,
    speed_scale: float,
    minimum_dt: float,
    max_dt: float,
    accel_limit: float,
    jerk_limit: float,
    hold_frames: int,
    num_candidates: int,
    lanes: int,  # threads per candidate: a CUDA warp's 32, or 1 on CPU
    out: wp.array1d(dtype=wp.float32),
):
    """Each query's smallest step over its feasible candidates (all when none is), a block per query."""
    batch_idx, thread = wp.tid()  # pyright: ignore[reportAssignmentType]
    group, lane = thread // lanes, thread % lanes
    best = float(1.0e9)
    best_any = float(1.0e9)
    for candidate in range(group, num_candidates, wp.block_dim() // lanes):
        row = batch_idx * num_candidates + candidate
        step = _constant_step(
            q, row, velocity_limits, dt, speed_scale, minimum_dt, max_dt, accel_limit, jerk_limit, hold_frames, lane,
            lanes,
        )  # fmt: skip
        best_any = wp.min(best_any, step)
        if scores[row] < 1.0e6:
            best = wp.min(best, step)
    best_any = wp.tile_extract(wp.tile_min(wp.tile(best_any)), 0)
    best = wp.tile_extract(wp.tile_min(wp.tile(best)), 0)
    if thread == 0:
        out[batch_idx] = wp.where(best < 1.0e9, best, best_any)


def constant_step(
    q: wp.array,
    velocity_limits: wp.array,
    dt: float,
    acceleration_limit: float,
    jerk_limit: float,
    config: Optional[RetimeConfig],
    out: wp.array,
    scores: Optional[wp.array] = None,
    num_candidates: int = 1,
):
    """Set `out` to each trajectory's shortest constant step under its joint derivative limits.

    Args:
        q: Trajectories `(batch, frames, dofs)`.
        velocity_limits: Each joint's velocity limit.
        dt: The planning step: every step without a config, and the longest without `config.max_dt`.
        acceleration_limit: Joint acceleration limit.
        jerk_limit: Joint jerk limit.
        config: The step's scale, bounds and held end frames; None keeps `dt`.
        out: One step per trajectory, or per query with `scores`.
        scores: Candidate scores, below 1e6 feasible: `out` holds each query's fastest feasible candidate's step.
        num_candidates: Candidates per query, with `scores`.
    """
    if config is None:
        out.fill_(dt)
        return
    lanes = 32 if q.device.is_cuda else 1
    limits = [velocity_limits, dt, config.speed_scale, config.minimum_dt, config.max_dt, acceleration_limit, jerk_limit]
    limits.append(config.virtual_hold_frames)
    if scores is None:
        block_dim = 32 if q.device.is_cuda else 256
        wp.launch(
            _constant_step_kernel, q.shape[0] * lanes, [q, *limits, lanes], [out], block_dim=block_dim, device=q.device
        )
        return
    wp.launch_tiled(
        _fastest_feasible_step_kernel,
        dim=[out.shape[0]],
        inputs=[q, scores, *limits, num_candidates, lanes],
        outputs=[out],
        block_dim=lanes * min(num_candidates, 32),  # a lane group per candidate, up to 32
        device=q.device,
    )


_vec5 = wp.types.vector(length=5, dtype=wp.float32)
_STRETCHES = 2  # rounds stretching the steps around frames over their limits, before stretching all free steps
_TOLERANCE = wp.constant(1.01)  # a plan's round stretches only while some frame is this far over its limits


@wp.func
def _quartic_derivatives(q: _vec5, t: _vec5, at: float) -> wp.vec3:
    """Velocity, acceleration and jerk at time `at` of the quartic through five samples `q` at times `t`."""
    out = wp.vec3(0.0)
    for i in range(5):
        # Lagrange basis i: its first three derivatives are 1, 2 and 6 times the sums of products of (at - t_j), j != i
        e1, e2, e3, denominator = float(0.0), float(0.0), float(0.0), float(1.0)
        for j in range(5):
            if j != i:
                d = at - t[j]
                e3 = e3 + e2 * d
                e2 = e2 + e1 * d
                e1 = e1 + d
                denominator *= t[i] - t[j]
        out += (q[i] - q[2]) / denominator * wp.vec3(e3, 2.0 * e2, 6.0 * e1)  # (the weights sum to 0)
    return out


@wp.func
def _segment_seconds(k: int, frames: wp.array1d(dtype=wp.int32), seconds: wp.array1d(dtype=wp.float32)) -> float:
    """Step k's share of its segment's fixed seconds, or 0 in a free segment."""
    for s in range(seconds.shape[0]):
        if k >= frames[s] and k < frames[s + 1] and seconds[s] > 0.0:
            return seconds[s] / float(frames[s + 1] - frames[s])
    return 0.0


@wp.func
def _frame_need(
    q: wp.array3d(dtype=wp.float32),
    row: int,
    frame: int,
    velocity_limits: wp.array1d(dtype=wp.float32),
    acceleration_limit: float,
    jerk_limit: float,
) -> float:
    """A frame's step under the limits by its unit-step five-point stencils (ends held), max over its joints."""
    worst = float(0.0)
    for dof in range(q.shape[2]):
        stencils = _held_stencils(q, row, frame, dof)
        velocity = stencils[0] / wp.max(velocity_limits[dof], 1.0e-8)
        acceleration = wp.sqrt(stencils[1] / acceleration_limit)
        jerk = wp.pow(stencils[2] / jerk_limit, 1.0 / 3.0)
        worst = wp.max(worst, wp.max(wp.max(velocity, acceleration), jerk))
    return worst


@wp.kernel
def _step_need_kernel(
    q: wp.array3d(dtype=wp.float32),
    velocity_limits: wp.array1d(dtype=wp.float32),
    acceleration_limit: float,
    jerk_limit: float,
    need: wp.array2d(dtype=wp.float32),  # (1, frames): every plan's, zeroed before
):
    """Each frame's step under the limits over every plan."""
    row, frame = wp.tid()  # pyright: ignore[reportAssignmentType]
    wp.atomic_max(need, 0, frame, _frame_need(q, row, frame, velocity_limits, acceleration_limit, jerk_limit))


@wp.func
def _frame_ratio(
    q: wp.array3d(dtype=wp.float32),
    time: wp.array2d(dtype=wp.float32),
    row: int,
    frame: int,
    velocity_limits: wp.array1d(dtype=wp.float32),
    acceleration_limit: float,
    jerk_limit: float,
) -> float:
    """A frame's worst five-point derivative (ends held) over its limits at the frames' times, as a time scale."""
    last = q.shape[1] - 1
    times = _vec5()
    for i in range(5):  # frames frame - 2 .. frame + 2, held still past the ends a step apart
        f = frame + i - 2
        before = float(wp.min(f, 0)) * (time[row, 1] - time[row, 0])
        after = float(wp.max(f - last, 0)) * (time[row, last] - time[row, last - 1])
        times[i] = time[row, wp.clamp(f, 0, last)] + before + after
    ratio = float(0.0)
    for dof in range(q.shape[2]):
        values = _vec5()
        for i in range(5):
            values[i] = q[row, wp.clamp(frame + i - 2, 0, last), dof]
        d = _quartic_derivatives(values, times, times[2])
        velocity = wp.abs(d[0]) / wp.max(velocity_limits[dof], 1.0e-8)
        acceleration = wp.sqrt(wp.abs(d[1]) / acceleration_limit)
        jerk = wp.pow(wp.abs(d[2]) / jerk_limit, 1.0 / 3.0)
        ratio = wp.max(ratio, wp.max(wp.max(velocity, acceleration), jerk) * 1.0001)
    return ratio


@wp.func
def _smooth_and_time(
    row: int,
    lane: int,
    scale: float,  # the free steps' stretch in the times
    max_step_ratio: float,
    share: wp.array2d(dtype=wp.float32),  # each step's fixed seconds, 0 where free
    steps: wp.array2d(dtype=wp.float32),
    time: wp.array2d(dtype=wp.float32),
):
    """The first lane: free steps grown so free neighbors differ by the ratio at most, forward then back; the times."""
    if lane == 0:
        n = steps.shape[1]
        for k in range(1, n):
            if share[row, k] == 0.0 and share[row, k - 1] == 0.0:
                steps[row, k] = wp.max(steps[row, k], steps[row, k - 1] / max_step_ratio)
        for k in range(n - 2, -1, -1):
            if share[row, k] == 0.0 and share[row, k + 1] == 0.0:
                steps[row, k] = wp.max(steps[row, k], steps[row, k + 1] / max_step_ratio)
        time[row, 0] = 0.0
        for k in range(n):
            time[row, k + 1] = time[row, k] + steps[row, k] * wp.where(share[row, k] > 0.0, 1.0, scale)


@wp.kernel
def _retime_kernel(
    q: wp.array3d(dtype=wp.float32),
    velocity_limits: wp.array1d(dtype=wp.float32),
    acceleration_limit: float,
    jerk_limit: float,
    frames: wp.array1d(dtype=wp.int32),
    seconds: wp.array1d(dtype=wp.float32),
    bounds: wp.vec4,  # speed scale, shortest and longest step, most one step outgrows its neighbor
    rounds: int,  # stretch rounds; -1: no retime, every free step the longest
    lanes: int,  # threads per plan: a CUDA warp's 32, or 1 on CPU
    need: wp.array2d(dtype=wp.float32),  # each frame's step under the limits
    frame_ratio: wp.array2d(dtype=wp.float32),  # each frame's derivatives over its limits, as a time scale
    share: wp.array2d(dtype=wp.float32),  # each step's fixed seconds, 0 where free
    steps: wp.array2d(dtype=wp.float32),
    time: wp.array2d(dtype=wp.float32),
):
    """A plan's frame times, a block per plan: each step what its frames need, stretched where over the limits."""
    tid = wp.tid()
    row, lane = tid // lanes, tid % lanes
    n = steps.shape[1]
    for frame in range(lane, n + 1, lanes):
        frame_need = _frame_need(q, row, frame, velocity_limits, acceleration_limit, jerk_limit)
        need[row, frame] = wp.where(rounds >= 0, frame_need, 0.0)
    for k in range(lane, n, lanes):
        share[row, k] = _segment_seconds(k, frames, seconds)
    row_sync()
    for k in range(lane, n, lanes):  # the first guess: what its two frames need
        free = wp.clamp(wp.max(need[row, k], need[row, k + 1]) / bounds[0], bounds[1], bounds[2])
        steps[row, k] = wp.where(share[row, k] > 0.0, share[row, k], free)
    row_sync()
    _smooth_and_time(row, lane, 1.0, bounds[3], share, steps, time)
    row_sync()
    for r in range(rounds + 1):  # stretch rounds (a plan within the limits stops, as it would alone), then all
        worst = float(1.0)
        for frame in range(lane, n + 1, lanes):
            ratio = _frame_ratio(q, time, row, frame, velocity_limits, acceleration_limit, jerk_limit) / bounds[0]
            frame_ratio[row, frame] = ratio
            worst = wp.max(worst, ratio)
        worst = warp_max(worst)
        row_sync()
        if r < rounds and worst > _TOLERANCE:
            for k in range(lane, n, lanes):  # a free step: by the worst frame whose stencil spans it
                stretch = float(1.0)
                for f in range(wp.max(k - 1, 0), wp.min(k + 3, n + 1)):
                    stretch = wp.max(stretch, frame_ratio[row, f])
                steps[row, k] = steps[row, k] * wp.where(share[row, k] > 0.0, 1.0, stretch)
            row_sync()
            _smooth_and_time(row, lane, 1.0, bounds[3], share, steps, time)
        elif r == rounds:
            _smooth_and_time(row, lane, worst, bounds[3], share, steps, time)
        row_sync()


@wp.kernel
def _uniform_times_kernel(total: wp.array1d(dtype=wp.float32), step: float, time: wp.array2d(dtype=wp.float32)):
    """Frames evenly apart: over each plan's `total` seconds, else `step` apart."""
    row, frame = wp.tid()  # pyright: ignore[reportAssignmentType]
    if total.shape[0] > 0:
        step = total[row] / float(time.shape[1] - 1)
    time[row, frame] = step * float(frame)


def retime_buffers(rows: int, num_frames: int, device: wp_device_type) -> Tuple[wp.array, ...]:
    """`retime`'s scratch for `rows` plans of `num_frames` frames, made before a CUDA graph captures it."""
    need, steps = wp.zeros((rows, num_frames), dtype=wp.float32, device=device), (rows, num_frames - 1)
    share = wp.zeros(steps, dtype=wp.float32, device=device)
    return need, wp.zeros_like(need), share, wp.zeros(steps, dtype=wp.float32, device=device)


def retime(
    q: wp.array,
    velocity_limits: wp.array,
    dt: float,
    acceleration_limit: float,
    jerk_limit: float,
    config: Optional[RetimeConfig],
    frames: wp.array,
    seconds: wp.array,
    time: wp.array,
    buffers: Optional[Tuple[wp.array, ...]] = None,
):
    """Set `time` to each frame's time: each free step what its frames need, stretched where over the limits.

    Args:
        q: Trajectories `(batch, frames, dofs)`, segments of fixed seconds held still.
        velocity_limits: Each joint's velocity limit.
        dt: The planning step: the longest step without `config.max_dt`.
        acceleration_limit: Joint acceleration limit.
        jerk_limit: Joint jerk limit.
        config: The steps' scale and bounds; None: every free step `dt`.
        frames: Each segment's first frame, then the last frame `(segments + 1,)`.
        seconds: Each segment's fixed seconds, spread evenly over its steps; 0 where free `(segments,)`.
        time: Each frame's time `(batch, frames)` (s).
        buffers: `retime_buffers` of `q`'s shape, else made anew.

    Example:
        >>> import numpy as np
        >>> import warp as wp
        >>> q = wp.array(np.linspace(0.0, 1.0, 9, dtype=np.float32)[None, :, None] ** 2, device="cpu")
        >>> time = wp.empty((1, 9), dtype=wp.float32, device="cpu")
        >>> config = RetimeConfig(speed_scale=1.0, max_dt=1.0)
        >>> frames, seconds = wp.array([0, 8], dtype=wp.int32, device="cpu"), wp.zeros(1, device="cpu")
        >>> retime(q, wp.array([1.0], dtype=wp.float32, device="cpu"), 0.25, 15.0, 500.0, config, frames, seconds, time)
        >>> steps = np.diff(time.numpy()[0])
        >>> bool(steps[-1] > steps[0])  # the joint speeds up: the last steps take longest
        True
    """
    rows, num_frames, _ = q.shape
    device = q.device
    need, frame_ratio, share, steps = buffers or retime_buffers(rows, num_frames, device)
    bounds = wp.vec4(1.0, dt, dt, 1.0e9)  # without a config: every free step `dt`
    if config is not None:
        ceiling = config.max_dt if config.max_dt > 0.0 else dt
        bounds = wp.vec4(config.speed_scale, config.minimum_dt, ceiling, config.max_step_ratio)
    lanes = 32 if wp.get_device(device).is_cuda else 1
    inputs = [q, velocity_limits, acceleration_limit, jerk_limit, frames, seconds, bounds]
    inputs += [_STRETCHES if config is not None else -1, lanes]
    outputs = [need, frame_ratio, share, steps, time]
    wp.launch(_retime_kernel, rows * lanes, inputs, outputs, block_dim=lanes, device=device)


@wp.kernel
def _scale_step_kernel(
    step: wp.array1d(dtype=wp.float32),
    scale: float,
    minimum_dt: float,
    dt: wp.array1d(dtype=wp.float32),
):
    batch_idx = wp.tid()
    dt[batch_idx] = wp.max(step[batch_idx] * scale, minimum_dt)


@wp.kernel
def _sample_kernel(
    q: wp.array3d(dtype=wp.float32),
    time: wp.array2d(dtype=wp.float32),  # each frame's time (s)
    anchors: wp.array1d(dtype=wp.int32),  # frames every plan passes as samples: 0, its waypoints, its last frame
    dt: float,  # the samples' step (s), at `speed_scale`
    speed_scale: float,
    out: wp.array3d(dtype=wp.float32),
    out_time: wp.array2d(dtype=wp.float32),  # each sample's time (s) `(batch, samples)`; empty to skip
):
    """Each segment between anchors over ceil(its time / dt) samples even in time, linear between frames; then held."""
    row, sample, dof = wp.tid()  # pyright: ignore[reportAssignmentType]
    last = q.shape[1] - 1
    n = int(0)
    at = float(-1.0)  # the sample's time in the plan; -1 past its end
    for k in range(anchors.shape[0] - 1):
        start, end = time[row, anchors[k]], time[row, anchors[k + 1]]
        count = wp.min(int(wp.ceil((end - start) / speed_scale / dt)), out.shape[1] - 1 - n)
        if at < 0.0 and sample < n + count:
            at = start + float(sample - n) / float(count) * (end - start)
        n += count
    timed = dof == 0 and out_time.shape[0] > 0
    if at < 0.0:
        if timed:
            out_time[row, sample] = time[row, last] / speed_scale + float(sample - n) * dt
        out[row, sample, dof] = q[row, last, dof]
        return
    if timed:
        out_time[row, sample] = at / speed_scale
    lo, hi = int(0), last  # the frames around `at`
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if time[row, mid] <= at:
            lo = mid
        else:
            hi = mid
    w = wp.clamp((at - time[row, lo]) / wp.max(time[row, hi] - time[row, lo], 1.0e-12), 0.0, 1.0)
    out[row, sample, dof] = (1.0 - w) * q[row, lo, dof] + w * q[row, hi, dof]


class TimingVar(Var):
    """The constant step, with no optimizer tangent; views, gathers, and integrates share its array."""

    def __init__(self, dt: wp.array):
        self.dt = dt

    @classmethod
    def full(cls, batch_size: int, dt: float, device: wp_device_type) -> "TimingVar":
        return cls(wp.full(batch_size, dt, dtype=wp.float32, device=device))

    def fill(self, dt: float):
        """Every trajectory at step `dt`."""
        self.dt.fill_(dt)

    def scale(self, step: wp.array, scale: float, minimum_dt: float):
        """Every trajectory at `scale` times its `step`, no shorter than `minimum_dt`."""
        wp.launch(
            _scale_step_kernel,
            dim=self.batch_size,
            inputs=[step, scale, minimum_dt],
            outputs=[self.dt],
            device=self.device,
        )

    @property
    def tangent_dim(self) -> int:
        return 0

    @property
    def batch_size(self) -> int:
        return int(self.dt.shape[0])

    @property
    def device(self) -> wp_device_type:
        return self.dt.device

    def clone(self) -> "TimingVar":
        return TimingVar(wp.clone(self.dt))

    def view(self, batch_size: int, offset: int = 0) -> "TimingVar":
        return self

    def integrate(
        self,
        velocity: ArrayLike,
        out: Optional["TimingVar"] = None,
        tangent_mask: Optional[wp.array] = None,
        weight_decay: float = 0.0,
        out_velocity: Optional[ArrayLike] = None,
    ) -> "TimingVar":
        return self if out is None else out

    def gather(self, indices: ArrayLike, out: Optional["TimingVar"] = None) -> "TimingVar":
        return self if out is None else out

    def accept(self, accept_mask: ArrayLike, proposed: "TimingVar") -> "TimingVar":
        return self


__all__ = ["RetimeConfig", "TimingVar", "constant_step", "retime", "retime_buffers"]
