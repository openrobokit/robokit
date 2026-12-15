"""BVH loader with forward kinematics, 100STYLE's SMPL-X joint mapping, and internal wxyz quaternions."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from robokit.xform.numpy import (
    axis_angle_to_quaternion,
    matrix_to_quaternion,
    quaternion_apply,
    quaternion_raw_multiply,
)


@dataclass
class BvhJoint:
    name: str
    parent: int  # parent index, -1 for root
    offset: np.ndarray  # (3,) rest-pose offset in cm
    channels: str  # euler order string, e.g. "yxz"
    channel_offset: int  # start index of its rotation channels in per-frame channel data


@dataclass
class BvhData:
    joints: List[BvhJoint]
    joint_names: List[str]
    parents: np.ndarray  # (J,) int, -1 for root
    offsets: np.ndarray  # (J, 3) rest offsets in cm
    end_site_offsets: Dict[str, np.ndarray]  # joint_name -> end site offset in cm
    num_frames: int
    frame_time: float
    local_quats: np.ndarray  # (T, J, 4) wxyz
    local_positions: np.ndarray  # (T, J, 3) in cm: each joint's offset, or its position channels where it has them


# --- BVH to SMPL-X joint name mapping ---
# 100STYLE's T-pose rest skeleton faces +z with its left at +x like SMPL's, so its joint frames are SMPL-X's too
STYLE100_TO_SMPLX_MAP: Dict[str, str] = {
    "Hips": "pelvis",
    "LeftHip": "left_hip",
    "RightHip": "right_hip",
    "LeftKnee": "left_knee",
    "RightKnee": "right_knee",
    "LeftAnkle": "left_ankle",
    "RightAnkle": "right_ankle",
    "LeftToe": "left_foot",
    "RightToe": "right_foot",
    "Chest": "spine1",
    "Chest2": "spine2",
    "Chest4": "spine3",
    "LeftCollar": "left_collar",
    "RightCollar": "right_collar",
    "LeftShoulder": "left_shoulder",
    "RightShoulder": "right_shoulder",
    "LeftElbow": "left_elbow",
    "RightElbow": "right_elbow",
    "LeftWrist": "left_wrist",
    "RightWrist": "right_wrist",
    "Neck": "neck",
    "Head": "head",
}


def _euler_to_quat(angles_rad: np.ndarray, order: str) -> np.ndarray:
    """Convert Euler angles (..., 3) rad to wxyz quats; `order` is a 3-char axis string like `"yxz"`, left-to-right."""
    axis_map = {
        "x": np.asarray([1, 0, 0], dtype=np.float32),
        "y": np.asarray([0, 1, 0], dtype=np.float32),
        "z": np.asarray([0, 0, 1], dtype=np.float32),
    }
    q0 = axis_angle_to_quaternion(angles_rad[..., 0, None] * axis_map[order[0]])
    q1 = axis_angle_to_quaternion(angles_rad[..., 1, None] * axis_map[order[1]])
    q2 = axis_angle_to_quaternion(angles_rad[..., 2, None] * axis_map[order[2]])
    return quaternion_raw_multiply(q0, quaternion_raw_multiply(q1, q2))


def _remove_quat_discontinuities(rotations: np.ndarray) -> np.ndarray:
    """Fix sign flips along the time axis. Shape (T, J, 4)."""
    rots_inv = -rotations
    for i in range(1, rotations.shape[0]):
        dot_orig = np.sum(rotations[i - 1 : i] * rotations[i : i + 1], axis=-1)
        dot_flip = np.sum(rotations[i - 1 : i] * rots_inv[i : i + 1], axis=-1)
        mask = (dot_orig < dot_flip)[..., np.newaxis]
        rotations[i] = mask * rots_inv[i] + (1.0 - mask) * rotations[i]
    return rotations


# --- BVH parser ---
_CHANNEL_MAP = {
    "Xrotation": "x",
    "Yrotation": "y",
    "Zrotation": "z",
}


def parse_bvh(path: Union[str, Path]) -> BvhData:
    """Parse a BVH file into `BvhData`, with Euler angles converted to continuous wxyz quaternions ready for FK."""
    path = Path(path)

    joints: List[BvhJoint] = []
    parents: List[int] = []
    offsets: List[np.ndarray] = []
    end_site_offsets: Dict[str, np.ndarray] = {}

    active = -1
    end_site = False
    euler_order: str = "yxz"
    channel_offset = 0
    position_channels: Dict[int, int] = {}  # joint -> start index of its position channels (any joint may have them)

    num_frames = 0
    frame_time = 0.0
    in_motion = False
    raw_frames: List[np.ndarray] = []

    with open(path) as f:
        for line in f:
            stripped = line.strip()

            if stripped in ("HIERARCHY", ""):
                continue

            if stripped == "MOTION":
                in_motion = True
                continue

            # --- header section ---
            if not in_motion:
                rmatch = re.match(r"ROOT\s+(\S+)", stripped)
                if rmatch:
                    name = rmatch.group(1)
                    joints.append(BvhJoint(name=name, parent=-1, offset=np.zeros(3), channels="", channel_offset=0))
                    parents.append(-1)
                    offsets.append(np.zeros(3, dtype=np.float64))
                    active = len(joints) - 1
                    continue

                jmatch = re.match(r"JOINT\s+(\S+)", stripped)
                if jmatch:
                    name = jmatch.group(1)
                    joints.append(BvhJoint(name=name, parent=active, offset=np.zeros(3), channels="", channel_offset=0))
                    parents.append(active)
                    offsets.append(np.zeros(3, dtype=np.float64))
                    active = len(joints) - 1
                    continue

                if "End Site" in stripped:
                    end_site = True
                    continue

                if "{" in stripped:
                    continue

                if "}" in stripped:
                    if end_site:
                        end_site = False
                    else:
                        active = parents[active]
                    continue

                offmatch = re.match(r"OFFSET\s+(\S+)\s+(\S+)\s+(\S+)", stripped)  # float() reads any literal
                if offmatch:
                    off = np.array([float(x) for x in offmatch.groups()], dtype=np.float64)
                    if end_site:
                        end_site_offsets[joints[active].name] = off
                    else:
                        offsets[active] = off
                        joints[active].offset = off
                    continue

                chanmatch = re.match(r"CHANNELS\s+(\d+)(.*)", stripped)
                if chanmatch:
                    parts = stripped.split()[2:]
                    rotations = [i for i, p in enumerate(parts) if p in _CHANNEL_MAP]
                    order = "".join(_CHANNEL_MAP[parts[i]] for i in rotations)
                    joints[active].channels = order
                    joints[active].channel_offset = channel_offset + rotations[0]
                    if "Xposition" in parts:
                        position_channels[active] = channel_offset + parts.index("Xposition")
                    channel_offset += len(parts)
                    euler_order = order
                    continue

            # --- motion section ---
            fmatch = re.match(r"Frames:\s+(\d+)", stripped)
            if fmatch:
                num_frames = int(fmatch.group(1))
                continue

            ftmatch = re.match(r"Frame Time:\s+(\S+)", stripped)
            if ftmatch:
                frame_time = float(ftmatch.group(1))
                continue

            # Parse one motion data line.
            values = stripped.split()
            if values and in_motion:
                raw_frames.append(np.array([float(v) for v in values], dtype=np.float64))

    num_frames = len(raw_frames)
    num_joints = len(joints)
    offsets_arr = np.array(offsets, dtype=np.float64)

    # Rotations per joint; translations are the offsets, but a joint's position channels (the root's, SOMA's hips) win.
    raw = np.stack(raw_frames) if raw_frames else np.zeros((0, channel_offset))
    all_euler = raw[:, np.array([j.channel_offset + np.arange(3) for j in joints])]
    local_positions = np.tile(offsets_arr, (num_frames, 1, 1))
    for j, start in position_channels.items():
        local_positions[:, j] = raw[:, start : start + 3]

    # Convert per-joint Euler angles together when all joints share the common rotation order.
    orders = [j.channels for j in joints]
    unique_orders = set(orders)
    if len(unique_orders) == 1 and euler_order:
        local_quats = _euler_to_quat(np.radians(all_euler), euler_order)
    else:
        local_quats = np.zeros((num_frames, num_joints, 4), dtype=np.float64)
        for j, joint in enumerate(joints):
            order = joint.channels if joint.channels else euler_order
            local_quats[:, j] = _euler_to_quat(np.radians(all_euler[:, j]), order)

    local_quats = local_quats.astype(np.float32)
    local_quats = _remove_quat_discontinuities(local_quats)

    return BvhData(
        joints=joints,
        joint_names=[j.name for j in joints],
        parents=np.array([j.parent for j in joints], dtype=np.int32),
        offsets=offsets_arr.astype(np.float32),
        end_site_offsets=end_site_offsets,
        num_frames=num_frames,
        frame_time=frame_time,
        local_quats=local_quats,
        local_positions=local_positions.astype(np.float32),
    )


# --- forward kinematics ---
def _quat_fk(
    local_quats: np.ndarray,
    local_pos: np.ndarray,
    parents: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized forward kinematics.

    Args:
        local_quats: (T, J, 4) wxyz local rotations.
        local_pos: (T, J, 3) translations from each joint's parent (the root's from the world) in cm.
        parents: (J,) parent indices, -1 for root.

    Returns:
        global_positions: (T, J, 3) in cm, BVH Y-up frame.
        global_quats: (T, J, 4) wxyz in BVH Y-up frame.
    """
    num_joints = local_quats.shape[1]

    gp = [local_pos[:, 0:1, :]]
    gr = [local_quats[:, 0:1, :]]

    for i in range(1, num_joints):
        pi = parents[i]
        gr_i = quaternion_raw_multiply(gr[pi], local_quats[:, i : i + 1, :])
        gp_i = quaternion_apply(gr[pi], local_pos[:, i : i + 1, :]) + gp[pi]
        gr.append(gr_i)
        gp.append(gp_i)

    global_quats = np.concatenate(gr, axis=1)
    global_positions = np.concatenate(gp, axis=1)
    return global_positions, global_quats


# --- coordinate conversion from BVH Y-up centimeters to Z-up meters ---
_Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)


def _convert_to_zup(
    positions_cm: np.ndarray,
    quats_wxyz: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert from BVH Y-up cm to Z-up meters.

    Args:
        positions_cm: (..., 3) positions in cm, Y-up.
        quats_wxyz: (..., 4) quaternions in wxyz, Y-up.

    Returns:
        positions_m: (..., 3) in meters, Z-up.
        quats_wxyz: (..., 4) in wxyz, Z-up.
    """
    positions_m = (positions_cm @ _Y_UP_TO_Z_UP.T) / 100.0
    quats_zup = quaternion_raw_multiply(matrix_to_quaternion(_Y_UP_TO_Z_UP).astype(np.float32), quats_wxyz)
    return positions_m, quats_zup


# --- public API ---
def get_bvh_motion(
    data: BvhData,
    human_joint_names: Sequence[str],
    tgt_fps: Optional[float] = None,
    name_map: Optional[Dict[str, str]] = None,
    rest: Optional[BvhData] = None,
) -> Tuple[np.ndarray, float]:
    """Run FK and return `[T, J, 7]` transforms in `human_joint_names` order, BVH joints named by `name_map`.

    Args:
        data: The parsed BVH.
        human_joint_names: The joints to return.
        tgt_fps: Subsample toward this frame rate.
        name_map: BVH joint name -> returned name (e.g. `STYLE100_TO_SMPLX_MAP`); None keeps the BVH's names.
        rest: The skeleton in a reference pose in its first frame; rotations are then relative to it.
    """
    global_pos_cm, global_quats = _quat_fk(data.local_quats, data.local_positions, data.parents)
    if rest is not None:
        if rest.joint_names != data.joint_names:
            raise ValueError("rest skeleton's joints differ from the motion's")
        _, rest_quats = _quat_fk(rest.local_quats[:1], rest.local_positions[:1], rest.parents)
        global_quats = quaternion_raw_multiply(global_quats, rest_quats * np.array([1, -1, -1, -1], np.float32))

    global_pos_m, global_quats_zup = _convert_to_zup(global_pos_cm, global_quats)

    src_fps = 1.0 / data.frame_time if data.frame_time > 0 else 30.0
    step = 1
    if tgt_fps is not None and 0 < tgt_fps < src_fps:
        step = max(1, round(src_fps / tgt_fps))
    actual_fps = src_fps / step

    name_to_idx = {name: i for i, name in enumerate(data.joint_names)}
    name_map = name_map if name_map is not None else {name: name for name in data.joint_names}

    foot_synthetics: Dict[str, Tuple[int, np.ndarray]] = {}
    for ankle_bvh, foot_smplx in [("LeftFoot", "left_foot"), ("RightFoot", "right_foot")]:
        if ankle_bvh in name_to_idx and ankle_bvh in data.end_site_offsets:
            foot_synthetics[foot_smplx] = (
                name_to_idx[ankle_bvh],
                data.end_site_offsets[ankle_bvh].astype(np.float32),
            )

    sample = np.arange(0, data.num_frames, step)
    T_by_name: Dict[str, np.ndarray] = {}
    for bvh_name, smplx_name in name_map.items():
        if bvh_name not in name_to_idx:
            continue
        idx = name_to_idx[bvh_name]
        T_by_name[smplx_name] = np.concatenate(
            [global_pos_m[sample, idx], global_quats_zup[sample, idx]], axis=-1
        ).astype(np.float32)

    for foot_smplx, (ankle_idx, end_off_cm) in foot_synthetics.items():
        ankle_quat_yup = global_quats[sample, ankle_idx]
        foot_pos_cm = global_pos_cm[sample, ankle_idx] + quaternion_apply(
            ankle_quat_yup, np.broadcast_to(end_off_cm, (len(sample), 3))
        )
        foot_pos_m, foot_quat = _convert_to_zup(foot_pos_cm, ankle_quat_yup)
        T_by_name[foot_smplx] = np.concatenate([foot_pos_m, foot_quat], axis=-1).astype(np.float32)

    missing = [name for name in human_joint_names if name not in T_by_name]
    if missing:
        raise ValueError(f"BVH does not provide joints: {missing}")
    return np.ascontiguousarray(np.stack([T_by_name[name] for name in human_joint_names], axis=1)), actual_fps


def load_bvh_motion(
    path: Union[str, Path],
    human_joint_names: Sequence[str],
    tgt_fps: Optional[float] = None,
    name_map: Optional[Dict[str, str]] = None,
    rest: Optional[BvhData] = None,
) -> Tuple[np.ndarray, float]:
    """Load a BVH file as ordered transforms plus FPS, its joints named by `name_map` (None: the BVH's names)."""
    return get_bvh_motion(parse_bvh(path), human_joint_names, tgt_fps=tgt_fps, name_map=name_map, rest=rest)
