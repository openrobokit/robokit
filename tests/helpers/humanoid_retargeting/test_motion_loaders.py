"""Motion loaders: BVH forward kinematics, OMOMO and MoCap grounding, and SMPL-X/SMPL+H clips on synthetic models."""

import pickle
from dataclasses import replace
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pytest

from robokit.helpers.humanoid_retargeting.loaders import (
    SMPLH_DEMO_JOINTS,
    get_smplx_motion,
    load_bvh_motion,
    load_omomo_clip,
    load_smplx_file,
    parse_bvh,
)
from robokit.smplx import SMPLH_JOINT_NAMES, SMPLX_JOINT_NAMES
from tests.helpers.humanoid_retargeting.smplx_stub import build_smplx_spec, stub_layout


def _write_bvh(path: Path, frames: Sequence[Sequence[float]], frame_time: float, leg_channels: str) -> Path:
    """Write a hips-leg-spine BVH: 6 root channels, then LeftUpLeg, LeftLeg, LeftFoot and Spine rotations."""
    zxy = "Zrotation Xrotation Yrotation"
    lines = ["HIERARCHY", "ROOT Hips", "{", "OFFSET 0.0 0.0 0.0", f"CHANNELS 6 Xposition Yposition Zposition {zxy}"]
    lines += ["JOINT LeftUpLeg", "{", "OFFSET 10.0 0.0 0.0", f"CHANNELS 3 {zxy}"]
    lines += ["JOINT LeftLeg", "{", "OFFSET 0.0 -40.0 0.0", f"CHANNELS 3 {leg_channels}"]
    lines += ["JOINT LeftFoot", "{", "OFFSET 0.0 -40.0 0.0", f"CHANNELS 3 {zxy}"]
    lines += ["End Site", "{", "OFFSET 0.0 -5.0 10.0", "}", "}", "}", "}"]
    lines += ["JOINT Spine", "{", "OFFSET 0.0 10.0 0.0", f"CHANNELS 3 {zxy}"]
    lines += ["End Site", "{", "OFFSET 0.0 10.0 0.0", "}", "}", "}"]
    lines += ["MOTION", f"Frames: {len(frames)}", f"Frame Time: {frame_time}"]
    lines += [" ".join(str(v) for v in frame) for frame in frames]
    path.write_text("\n".join(lines) + "\n")
    return path


def _frame(hips_rot: Sequence[float] = (0, 0, 0), leg: Sequence[float] = (0, 0, 0), spine_y: float = 0.0) -> List:
    """One 18-channel frame with the hips at (100, 90, 0) cm."""
    return [100.0, 90.0, 0.0, *hips_rot, 0.0, 0.0, 0.0, *leg, 0.0, 0.0, 0.0, 0.0, 0.0, spine_y]


class TestBvhLoader:
    _NAMES = ("pelvis", "left_hip", "left_knee", "left_ankle", "left_foot", "spine1")

    @pytest.mark.regression("#495")
    def test_parse_reads_any_float_literal(self, tmp_path: Path):
        """Offsets, frame time and motion values may use exponents, explicit signs and a bare leading dot."""
        path = _write_bvh(tmp_path / "a.bvh", [_frame()], 0.01, "Zrotation Xrotation Yrotation")
        text = path.read_text()
        for old, new in (
            ("OFFSET 10.0 0.0 0.0", "OFFSET 1.0E+01 -.5 +1e-3"),
            ("Frame Time: 0.01", "Frame Time: 8.333e-03"),
            ("100.0 90.0 0.0", "1e2 9.0E+01 -.0"),
        ):
            text = text.replace(old, new)
        path.write_text(text)
        data = parse_bvh(path)
        np.testing.assert_allclose(data.offsets[1], [10.0, -0.5, 0.001], rtol=1e-6)
        assert data.frame_time == 8.333e-03
        np.testing.assert_array_equal(data.local_positions[:, 0], [[100.0, 90.0, 0.0]])

    def test_position_channels_on_any_joint(self, tmp_path: Path):
        """A non-root joint's position channels (as SOMA's hips) replace its offset; later channels stay aligned."""
        zxy, frame = "Zrotation Xrotation Yrotation", _frame(leg=(30, 0, 0))
        plain = parse_bvh(_write_bvh(tmp_path / "a.bvh", [frame], 0.01, zxy))
        text = (tmp_path / "a.bvh").read_text()
        text = text.replace(
            "OFFSET 10.0 0.0 0.0\nCHANNELS 3", "OFFSET 10.0 0.0 0.0\nCHANNELS 6 Xposition Yposition Zposition"
        )
        text = text.replace(" ".join(map(str, frame)), " ".join(map(str, [*frame[:6], 20.0, 0.0, 0.0, *frame[6:]])))
        (tmp_path / "b.bvh").write_text(text)
        data = parse_bvh(tmp_path / "b.bvh")
        np.testing.assert_array_equal(data.local_quats, plain.local_quats)
        np.testing.assert_array_equal(data.local_positions[0, 1], [20.0, 0.0, 0.0])
        np.testing.assert_array_equal(data.local_positions[0, 2:], plain.local_positions[0, 2:])

    def test_mixed_channel_orders_convert_per_joint(self, tmp_path: Path):
        """A joint with its own rotation order uses it: LeftLeg `X Y Z` (90, 0, 90) points the shin along +x."""
        frames = [_frame(leg=(90, 0, 0)), _frame(leg=(90, 0, 90))]
        T, _ = load_bvh_motion(
            _write_bvh(tmp_path / "a.bvh", frames, 0.01, "Xrotation Yrotation Zrotation"), ["LeftFoot"]
        )
        np.testing.assert_allclose(T[0, 0, :3], [1.1, 0.4, 0.5], atol=1e-5)
        np.testing.assert_allclose(T[1, 0, :3], [1.5, 0.0, 0.5], atol=1e-5)


class TestOmomoLoaders:
    @staticmethod
    def _joints(num_frames: int, order: Sequence[str], toe_z: float) -> np.ndarray:
        """Joints at distinct heights above `toe_z`, both toes at `toe_z`."""
        joints = np.zeros((num_frames, len(order), 3), dtype=np.float32)
        joints[..., 0] = np.arange(len(order)) * 0.01
        joints[..., 2] = toe_z + 0.02 * np.arange(len(order))
        joints[:, :, 1] = np.arange(num_frames)[:, None] * 0.1
        for name in order:
            if "Toe" in name:
                joints[:, order.index(name), 2] = toe_z
        return joints

    @pytest.mark.torch
    def test_omomo_clip_grounds_and_scales(self, tmp_path: Path):
        """Toes land on z=0, joints scale by `robot / human` height, and the object scales its xy and its z motion."""
        import torch

        joints = self._joints(4, SMPLH_DEMO_JOINTS, toe_z=0.05)
        data = np.zeros((4, 591), dtype=np.float32)
        data[:, 162:318] = joints.reshape(4, -1)
        data[:, 318:325] = [1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0]
        data[:, 320] += np.arange(4) * 0.1
        torch.save(torch.from_numpy(data), tmp_path / "clip.pt")
        (tmp_path / "heights.pkl").write_bytes(pickle.dumps({"sub1": 1.65}))
        names = ["Pelvis", "L_Toe", "R_Wrist"]
        T_human, T_object, fps, scale = load_omomo_clip(
            str(tmp_path / "clip.pt"), str(tmp_path / "heights.pkl"), "sub1", names
        )
        assert (fps, T_human.shape) == (30.0, (4, 3, 7))
        np.testing.assert_allclose(scale, 1.32 / 1.65)
        expected = (joints[:, [SMPLH_DEMO_JOINTS.index(n) for n in names]] - [0.0, 0.0, 0.05]) * scale
        np.testing.assert_allclose(T_human[..., :3], expected, atol=1e-6)
        np.testing.assert_array_equal(T_human[..., 3:], np.tile([1.0, 0.0, 0.0, 0.0], (4, 3, 1)))
        np.testing.assert_allclose(T_object[:, :2], np.tile([1.0, 2.0], (4, 1)) * scale, atol=1e-6)
        np.testing.assert_allclose(T_object[:, 2], 0.5 + np.arange(4) * 0.1 * scale, atol=1e-6)
        np.testing.assert_array_equal(T_object[:, 3:], np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)))


class TestSmplxLoader:
    @staticmethod
    def _clip(path: Path, num_frames: int, gender: str, beta0: float, **extra: np.ndarray) -> Path:
        """Write an AMASS-style clip translating the body by 0.1 m in x per frame, in its rest pose."""
        trans = np.zeros((num_frames, 3), dtype=np.float32)
        trans[:, 0] = 0.1 * np.arange(num_frames)
        betas = np.zeros(16, dtype=np.float32)
        betas[0] = beta0
        np.savez(path, poses=np.zeros((num_frames, 165), np.float32), trans=trans, betas=betas, gender=gender, **extra)
        return path

    def test_frame_rate_keys_and_resampling(self, tmp_path: Path, stub_body_models: Tuple[str, List[Tuple[str, str]]]):
        """Either frame-rate key is read (60 fps otherwise); only integer ratios downsample; names pick columns."""
        root, _ = stub_body_models
        motion = load_smplx_file(str(self._clip(tmp_path / "clip.npz", 8, "male", 0.0)), root, device="cpu")
        assert motion.mocap_frame_rate == 60.0
        motion = replace(motion, raw={**motion.raw, "mocap_frame_rate": np.array(120.0)})
        T, fps = get_smplx_motion(motion, ["left_wrist", "pelvis"], tgt_fps=30)
        assert (T.shape, fps) == ((2, 2, 7), 30.0)
        indices = [SMPLX_JOINT_NAMES.index("left_wrist"), 0]
        np.testing.assert_array_equal(T, motion.T_world_joint_xyz_wxyz[::4, indices])
        T, fps = get_smplx_motion(motion, ["pelvis"], tgt_fps=50)
        assert (len(T), fps) == (8, 120.0)


class TestSmplhLoader:
    def test_rest_and_rotated_root(self, tmp_path: Path):
        """A synthetic SMPL+H model (its joints as its first vertices) at rest, then turned 90 degrees about x."""
        rest_by_name, _ = stub_layout()
        rest = np.stack([rest_by_name[name] for name in SMPLH_JOINT_NAMES])
        smplx_parents = build_smplx_spec().parents
        parents = [-1] + [
            SMPLH_JOINT_NAMES.index(SMPLX_JOINT_NAMES[smplx_parents[SMPLX_JOINT_NAMES.index(n)]])
            for n in SMPLH_JOINT_NAMES[1:]
        ]
        v_template = np.zeros((6890, 3))
        v_template[:52] = rest
        weights = np.zeros((6890, 52))
        weights[np.arange(6890), np.where(np.arange(6890) < 52, np.arange(6890), 0)] = 1.0  # rigid: joint j's own
        (tmp_path / "smplh").mkdir()
        np.savez(
            tmp_path / "smplh" / "SMPLH_MALE.npz",
            v_template=v_template,
            shapedirs=np.zeros((6890, 3, 16)),
            posedirs=np.zeros((6890, 3, 459)),
            J_regressor=np.eye(52, 6890),
            kintree_table=np.array([[4294967295, *parents[1:]], np.arange(52)]),
            weights=weights,
            f=np.array([[0, 1, 2]], dtype=np.uint32),
        )
        poses = np.zeros((2, 156))
        poses[1, 0] = np.pi / 2
        clip = {"poses": poses, "trans": np.full((2, 3), 0.5), "betas": np.zeros(16), "gender": np.array(b"male")}
        motion = load_smplx_file(clip, str(tmp_path), device="cpu", compute_vertices=False, model="smplh")
        T = motion.T_world_joint_xyz_wxyz
        assert (motion.spec.joint_names, T.shape) == (SMPLH_JOINT_NAMES, (2, 52, 7))
        np.testing.assert_allclose(T[0, :, :3], rest + 0.5, atol=1e-6)
        np.testing.assert_allclose(T[1, 0, 3:], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], atol=1e-6)
        wrist = rest[SMPLH_JOINT_NAMES.index("left_wrist")] - rest[0]
        np.testing.assert_allclose(T[1, 20, :3], rest[0] + 0.5 + [wrist[0], -wrist[2], wrist[1]], atol=1e-5)
        assert motion.human_height == pytest.approx(rest[:, 1].max())

        # y_up: the same world turned to Z-up, then lifted so the lowest joints sit at their rest height over the soles
        up = load_smplx_file(clip, str(tmp_path), device="cpu", compute_vertices=False, model="smplh", y_up=True)
        T_up, z_up = up.T_world_joint_xyz_wxyz, T[..., :3] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]).T
        np.testing.assert_allclose(T_up[..., :2], z_up[..., :2], atol=1e-5)
        np.testing.assert_allclose(T_up[..., 2] - z_up[..., 2], T_up[0, 0, 2] - z_up[0, 0, 2], atol=1e-5)
        rest_z = rest[:, 1].min() - min(rest[:, 1].min(), 0.0)  # the other template vertices sit at the origin
        assert np.percentile(T_up[..., 2].min(axis=1), 5) == pytest.approx(rest_z, abs=1e-5)
        np.testing.assert_allclose(T_up[0, 0, 3:], [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], atol=1e-6)
