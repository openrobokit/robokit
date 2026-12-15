"""The hand datasets' MANO conventions: one hand, written in each source's own format, loads as the same keypoints."""

import importlib
import json
import pickle
from pathlib import Path
from typing import Tuple
from unittest.mock import Mock

import numpy as np
import pytest
import trimesh

from robokit.assets.body_models import mano
from robokit.assets.datasets import (
    HandDataset,
    arctic,
    dexterhand,
    dexycb,
    gigahands,
    grab,
    h2o,
    ho3d,
    hocap,
    hoi4d,
    hot3d,
    mano_spec,
    oakink,
    oakink2,
    parahome,
    taco,
)
from robokit.xform.numpy import (
    axis_angle_to_matrix,
    axis_angle_to_quaternion,
    inverse_tf_mat,
    matrix_to_axis_angle,
    pose7_to_tf_mat,
    quaternion_to_matrix,
    rot_tl_to_tf_mat,
    tf_mat_to_pose7,
)


_MANO_ROOT = Path(__file__).resolve().parents[2] / "fixtures"


class _Tensor:
    """Stands in for the torch tensors in OakInk2's pickles."""

    def __init__(self, array: np.ndarray) -> None:
        self.array = np.asarray(array, np.float32)

    def numpy(self) -> np.ndarray:
        return self.array

    def __getitem__(self, index: int) -> "_Tensor":
        return _Tensor(self.array[index])


class TestHandDatasets:
    def test_sources_agree(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(mano, "DIR", _MANO_ROOT)
        spec = mano_spec("right", "cpu").spec
        meta = spec.metadata
        hands_mean = np.asarray(meta["hands_mean"], np.float32)
        rng = np.random.default_rng(0)
        T = 3
        rot, trans, betas = rng.normal(0, 0.5, (T, 3)), rng.normal(0, 0.1, (T, 3)), rng.normal(0, 0.5, 10)
        thetas = rng.normal(0, 0.5, (T, 15))
        fingers = thetas @ np.asarray(meta["hands_components"], np.float32)[:15]  # offsets from the hand mean

        # ARCTIC (the smplx layer): the reference, its wrist turned by `rot`
        (tmp_path / "arctic/raw_seqs/s01").mkdir(parents=True)
        right = {"rot": rot, "pose": fingers, "trans": trans, "shape": betas}
        np.save(tmp_path / "arctic/raw_seqs/s01/a.mano.npy", np.array({"right": right}), allow_pickle=True)
        monkeypatch.setattr(arctic, "data_dir", lambda: tmp_path / "arctic")
        hand = arctic.load_clip("s01/a", device="cpu")[0]["right"]
        keypoints, q_wxyz_world_wrist = hand["keypoints"], hand["q_wxyz_world_wrist"]
        assert keypoints.shape == (T, 21, 3)
        np.testing.assert_allclose(quaternion_to_matrix(q_wxyz_world_wrist), axis_angle_to_matrix(rot), atol=1e-5)
        wrist = keypoints[:, 0]

        # objects: one box's world pose, written in each source's own format; ARCTIC's lid turns about the base's -z
        box, obj_rot, obj_trans = (
            trimesh.creation.box((0.1, 0.2, 0.3)),
            rng.normal(0, 1, (T, 3)),
            rng.normal(0, 1, (T, 3)),
        )
        T_world_object = rot_tl_to_tf_mat(axis_angle_to_matrix(obj_rot), obj_trans)
        (tmp_path / "arctic/meta/object_vtemplates/a").mkdir(parents=True)
        for part in ("top", "bottom"):
            box.copy().apply_scale(1000).export(tmp_path / f"arctic/meta/object_vtemplates/a/{part}.obj")
        angle = rng.normal(0, 1, (T, 1))
        np.save(tmp_path / "arctic/raw_seqs/s01/a.object.npy", np.concatenate([angle, obj_rot, obj_trans * 1000], 1))
        T_lid = T_world_object @ rot_tl_to_tf_mat(axis_angle_to_matrix(angle * [0, 0, -1]))
        expected = {"arctic": [T_world_object, T_lid], "grab": [T_world_object], "h2o": [T_world_object]}
        expected["ho3d"] = [T_world_object]
        (tmp_path / "dexycb/models/011_banana").mkdir(parents=True)  # YCB-Video's models, as HO-3D's objects
        box.export(tmp_path / "dexycb/models/011_banana/textured_simple.obj")
        monkeypatch.setattr(dexycb, "DIR", tmp_path / "dexycb")
        box.copy().apply_translation((0.5, 0, 0)).export(tmp_path / "box.ply")  # OakInk2's and OakInk's
        mesh_path = Mock(return_value=tmp_path / "box.ply")
        monkeypatch.setattr(oakink2, "mesh_path", mesh_path)
        monkeypatch.setattr(oakink, "mesh_path", mesh_path)

        # HOT3D: 15 PCA coefficients and `wrist_xform`; a last frame without a right hand is dropped
        folder = tmp_path / "hot3d"
        folder.mkdir()
        (folder / "__hand_shapes.json__").write_text(json.dumps({"mano": betas.tolist()}))
        for f in range(T + 1):
            pose = {"thetas": thetas[f].tolist(), "wrist_xform": [*rot[f], *trans[f]]} if f < T else None
            (folder / f"{f:06d}.hands.json").write_text(json.dumps({"right": {"mano_pose": pose}} if pose else {}))
        monkeypatch.setattr(hot3d, "clip_dir", lambda clip: folder)

        # OakInk2: 120 fps absolute quaternions (flat hand mean), its wrist joint at `tsl`
        pose_aa = np.concatenate([rot[:, None], (fingers + hands_mean).reshape(T, 15, 3)], axis=1)
        q_wxyz = axis_angle_to_quaternion(pose_aa)
        raw = {}
        for f in range(4 * T):
            i = f // 4
            raw[f] = {"rh__pose_coeffs": _Tensor(q_wxyz[i][None]), "rh__tsl": _Tensor(wrist[i][None])}
            raw[f]["rh__betas"] = _Tensor(betas[None])
        obj_transf = {"o": {f: T_world_object[f // 4] for f in range(4 * T) if f != 4}}  # frame 4 untracked
        (tmp_path / "oakink2.pkl").write_bytes(
            pickle.dumps({"raw_mano": raw, "obj_list": ["o"], "obj_transf": obj_transf})
        )
        monkeypatch.setattr(oakink2, "anno_path", lambda clip: tmp_path / "oakink2.pkl")

        # TACO (manopth): 48 absolute axis-angles (flat hand mean), its wrist joint at `hand_trans`
        (tmp_path / "taco").mkdir()
        frames = {
            f"{i + 1:05d}": {"hand_pose": _Tensor(pose_aa[i].ravel()), "hand_trans": _Tensor(wrist[i])}
            for i in range(T)
        }
        (tmp_path / "taco/right_hand.pkl").write_bytes(pickle.dumps(frames))
        (tmp_path / "taco/right_hand_shape.pkl").write_bytes(pickle.dumps({"hand_shape": _Tensor(betas)}))
        monkeypatch.setattr(taco, "clip_dir", lambda clip: tmp_path / "taco")

        # GigaHands (EasyMocap): the model about its own origin, rotated by `Rh` and moved by `Th`
        j0 = wrist - trans  # the rest wrist joint, where the smplx layer turns the hand
        Th = wrist - np.einsum("fij,fj->fi", axis_angle_to_matrix(rot), j0)
        (tmp_path / "gigahands/params").mkdir(parents=True)
        params = {"poses": np.concatenate([np.zeros((T, 3)), fingers], 1).tolist(), "shapes": [betas.tolist()]}
        params.update(Rh=rot.tolist(), Th=Th.tolist())
        (tmp_path / "gigahands/params/000.json").write_text(json.dumps({"right": params}))
        monkeypatch.setattr(gigahands, "session_dir", lambda session: tmp_path / "gigahands")

        # H2O (manopth, flat hand mean): about the model origin in the head camera's frame, `cam_pose` to the world
        R_world_cam, t_world_cam = axis_angle_to_matrix(np.array([0.3, -0.2, 0.5])), np.array([0.1, 0.2, 0.3])
        rot_cam = matrix_to_axis_angle(R_world_cam.T @ axis_angle_to_matrix(rot))
        transl_cam = (wrist - t_world_cam) @ R_world_cam - j0
        cam4 = tmp_path / "h2o/subject1/h1/0/cam4"
        (cam4 / "hand_pose_mano").mkdir(parents=True)
        (cam4 / "cam_pose").mkdir()
        for f in range(T):
            right = [1.0, *transl_cam[f], *rot_cam[f], *(fingers[f] + hands_mean), *betas]
            np.savetxt(cam4 / f"hand_pose_mano/{f:06d}.txt", np.array([0.0] * 62 + right)[None])
            T_world_cam = np.block([[R_world_cam, t_world_cam[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            np.savetxt(cam4 / f"cam_pose/{f:06d}.txt", T_world_cam.reshape(1, 16))
        (cam4 / "obj_pose_rt").mkdir()
        for f in range(T):  # class 1, the book, then `T_cam_object`
            row = [1.0, *(inverse_tf_mat(T_world_cam) @ T_world_object[f]).ravel()]
            np.savetxt(cam4 / f"obj_pose_rt/{f:06d}.txt", np.array(row)[None])
        (tmp_path / "h2o/object/book").mkdir(parents=True)
        box.export(tmp_path / "h2o/object/book/book.obj")
        monkeypatch.setattr(h2o, "data_dir", lambda: tmp_path / "h2o")

        # GRAB (the smplx layer): 120 fps, flat hand mean, the subject's template mesh in place of betas
        (tmp_path / "grab/s1").mkdir(parents=True)
        (tmp_path / "grab/subject_meshes").mkdir()
        params = {"global_orient": rot, "fullpose": fingers + hands_mean, "transl": trans}
        params = {k: np.repeat(np.asarray(v, np.float32), 4, axis=0) for k, v in params.items()}
        obj = {"global_orient": matrix_to_axis_angle(np.swapaxes(T_world_object[:, :3, :3], 1, 2)), "transl": obj_trans}
        obj = {k: np.repeat(v, 4, axis=0) for k, v in obj.items()}  # GRAB turns row vectors by `R`: `R`'s transpose
        rhand, object_ = np.array({"params": params}), np.array({"params": obj})
        np.savez(tmp_path / "grab/s1/a.npz", rhand=rhand, object=object_, obj_name="cube")
        (tmp_path / "grab/object_meshes").mkdir()
        box.export(tmp_path / "grab/object_meshes/cube.ply")
        v_template = spec.v_template + spec.shapedirs[..., :10] @ betas
        trimesh.Trimesh(v_template, spec.faces, process=False).export(tmp_path / "grab/subject_meshes/s1_rhand.ply")
        monkeypatch.setattr(grab, "data_dir", lambda: tmp_path / "grab")

        # HO-3D and HOI4D (manopth, flat hand mean): about the model origin; HO-3D's last frame failed annotation
        (tmp_path / "ho3d/train/a/meta").mkdir(parents=True)
        for f in range(T + 1):
            hand = {"handPose": pose_aa[f].ravel(), "handTrans": trans[f], "handBeta": betas} if f < T else None
            meta = hand or {"handPose": None, "handTrans": None, "handBeta": None}
            pose = {"objRot": obj_rot[f], "objTrans": obj_trans[f]} if f < T else {"objRot": None, "objTrans": None}
            meta.update(pose, objName="011_banana")
            (tmp_path / f"ho3d/train/a/meta/{f:04d}.pkl").write_bytes(pickle.dumps(meta))
        monkeypatch.setattr(ho3d, "data_dir", lambda: tmp_path / "ho3d")
        (tmp_path / "hoi4d/handpose_right_hand/a").mkdir(parents=True)
        for f in range(T):  # from frame 10, at 15 fps
            hand = {"poseCoeff": pose_aa[f].ravel(), "trans": trans[f], "beta": betas}
            (tmp_path / f"hoi4d/handpose_right_hand/a/{10 + f}.pickle").write_bytes(pickle.dumps(hand))
        monkeypatch.setattr(hoi4d, "data_dir", lambda: tmp_path / "hoi4d")

        # OakInk v1 (manotorch, as OakInk2): a file per frame and camera; frame 11 is missing, so later frames drop
        (tmp_path / "oakink/general_info").mkdir(parents=True)
        for i in range(T):
            hand = {"hand_pose": _Tensor(q_wxyz[i]), "hand_tsl": _Tensor(wrist[i]), "hand_shape": _Tensor(betas)}
            info = {"hand_anno": hand, "obj_anno": _Tensor(T_world_object[i])}
            (tmp_path / f"oakink/general_info/a__t__0__{10 + i}__0.pkl").write_bytes(pickle.dumps(info))
        (tmp_path / f"oakink/general_info/a__t__0__{10 + T + 1}__0.pkl").write_bytes(pickle.dumps(info))
        monkeypatch.setattr(oakink, "anno_dir", lambda: tmp_path / "oakink")
        assert oakink.clip_names() == ["a__t__0"]

        # HO-Cap (manopth, 45 PCA coefficients about the mean hand): `poses_m.npy` holds the right hand, then the left
        (tmp_path / "hocap/subject_1/a").mkdir(parents=True)
        (tmp_path / "hocap/calibration/mano").mkdir(parents=True)
        right = np.concatenate([rot, thetas, np.zeros((T, 30)), trans], axis=1)
        np.save(tmp_path / "hocap/subject_1/a/poses_m.npy", np.stack([right, -np.ones_like(right)]).astype(np.float32))
        (tmp_path / "hocap/calibration/mano/subject_1.yaml").write_text(json.dumps({"betas": betas.tolist()}))
        monkeypatch.setattr(hocap, "data_dir", lambda: tmp_path / "hocap")

        # ParaHome: mocap joint positions (23 body joints, then 25 per hand), no MANO
        joints = np.zeros((T, 73, 3), np.float32)
        joints[:, 48 + np.array(parahome.KEYPOINTS)] = keypoints
        (tmp_path / "parahome/s1").mkdir(parents=True)
        (tmp_path / "parahome/s1/joint_positions.pkl").write_bytes(pickle.dumps(joints))
        monkeypatch.setattr(parahome, "seq_dir", lambda: tmp_path / "parahome")
        hand = parahome.load_clip("s1", device="cpu")[0]["right"]
        parahome_keypoints, q_parahome = hand["keypoints"], hand["q_wxyz_world_wrist"]
        np.testing.assert_allclose(parahome_keypoints, keypoints, atol=1e-6)
        assert np.abs((q_parahome * q_wxyz_world_wrist).sum(-1)).min() > 0.99  # its palm's fit, from MANO's mean shape

        cases: Tuple[Tuple[HandDataset, str], ...] = (
            ("oakink", "a__t__0"),
            ("hocap", "subject_1/a"),
            ("hoi4d", "a"),
            ("ho3d", "a"),
            ("grab", "s1/a"),
            ("h2o", "subject1/h1/0"),
            ("hot3d", "clip"),
            ("oakink2", "seq"),
            ("taco", "(a, b, c)/0001"),
            ("gigahands", "p001-a/000"),
            ("arctic", "s01/a"),
        )
        for dataset, clip in cases:
            hands, tracks = importlib.import_module(f"robokit.assets.datasets.{dataset}").load_clip(
                clip, device="cpu", objects=dataset in expected
            )
            other, q_other = hands["right"]["keypoints"], hands["right"]["q_wxyz_world_wrist"]
            assert len(tracks) == len(expected.get(dataset, [])), dataset
            for (mesh, pose), T_expected in zip(tracks, expected.get(dataset, [])):
                np.testing.assert_allclose(mesh.extents, box.extents, atol=1e-6, err_msg=dataset)  # in metres
                np.testing.assert_allclose(pose7_to_tf_mat(pose), T_expected, atol=1e-5, err_msg=dataset)
            if dataset == "hoi4d":  # interpolated to 30 fps: every other frame is a midpoint
                assert len(other) == 2 * T - 1
                np.testing.assert_allclose(other[1::2], (other[:-1:2] + other[2::2]) / 2, atol=1e-6)
                other, q_other = other[::2], q_other[::2]
            np.testing.assert_allclose(other, keypoints, atol=1e-4, err_msg=dataset)
            np.testing.assert_allclose(np.abs((q_other * q_wxyz_world_wrist).sum(-1)), 1.0, atol=1e-5, err_msg=dataset)

        # Objects: OakInk2's every 4th `obj_transf` (NaN if untracked); OakInk's `obj_anno`, about its mesh's box center
        expected_pose = tf_mat_to_pose7(T_world_object)
        ((mesh, pose),) = oakink2.load_clip("seq", device="cpu", objects=True)[1]
        np.testing.assert_allclose(mesh.bounds.mean(0), [0.5, 0, 0], atol=1e-6)
        assert np.isnan(pose[1]).all()
        np.testing.assert_allclose(pose[[0, 2]], expected_pose[[0, 2]], atol=1e-5)
        mesh_path.assert_called_once_with("o")
        ((mesh, pose),) = oakink.load_clip("a__t__0", device="cpu", objects=True)[1]
        np.testing.assert_allclose(mesh.bounds.mean(0), 0, atol=1e-6)
        np.testing.assert_allclose(pose, expected_pose, atol=1e-5)
        mesh_path.assert_called_with("a")

        # Objects: HOT3D's `T_world_from_object` per frame (object 10 untracked at frame 1), HO-Cap's q_xyzw and t
        q_wxyz_object = axis_angle_to_quaternion(rng.normal(0, 1, (T + 1, 3)))
        t = rng.normal(0, 0.3, (T + 1, 3))
        box.export(tmp_path / "box.glb")
        for f in range(T + 1):
            q, xyz = q_wxyz_object[f].tolist(), t[f].tolist()
            pose = {"T_world_from_object": {"quaternion_wxyz": q, "translation_xyz": xyz}}
            frame = {"3": [pose], **({"10": [pose]} if f != 1 else {})}
            (folder / f"{f:06d}.objects.json").write_text(json.dumps(frame))
        monkeypatch.setattr(hot3d, "object_path", lambda bop_id: tmp_path / "box.glb")
        (tmp_path / "hocap/models/A").mkdir(parents=True)
        box.export(tmp_path / "hocap/models/A/cleaned_mesh_10000.obj")
        (tmp_path / "hocap/subject_1/a/meta.yaml").write_text("object_ids: [A]")
        poses_o = np.concatenate([q_wxyz_object[:T, [1, 2, 3, 0]], t[:T]], -1)[None]  # one object
        np.save(tmp_path / "hocap/subject_1/a/poses_o.npy", poses_o)
        monkeypatch.setattr(hocap, "object_dir", lambda: tmp_path / "hocap")
        object_cases: Tuple[Tuple[HandDataset, str, list], ...] = (
            ("hot3d", "clip", [np.ones(T, bool), np.arange(T) != 1]),  # objects 3, then 10
            ("hocap", "subject_1/a", [np.ones(T, bool)]),
        )
        for dataset, clip, tracked in object_cases:
            assert importlib.import_module(f"robokit.assets.datasets.{dataset}").load_clip(clip, device="cpu")[1] == []
            tracks = importlib.import_module(f"robokit.assets.datasets.{dataset}").load_clip(
                clip, device="cpu", objects=True
            )[1]
            assert len(tracks) == len(tracked)
            for (mesh, pose), ok in zip(tracks, tracked):  # HOT3D's last frame: no right hand
                assert len(mesh.faces) == 12
                assert pose.shape == (T, 7)
                assert np.isnan(pose[~ok]).all()
                np.testing.assert_allclose(pose[ok, :3], t[:T][ok], atol=1e-6, err_msg=dataset)
                np.testing.assert_allclose(np.abs((pose[ok, 3:] * q_wxyz_object[:T][ok]).sum(-1)), 1, atol=1e-5)

    def test_taco_gigahands_objects(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """TACO's and GigaHands' objects: meshes, world poses at the hand's frames, NaN beyond GigaHands' keyframes."""
        monkeypatch.setattr(mano, "DIR", _MANO_ROOT)
        mesh_path = tmp_path / "box.ply"
        trimesh.creation.box((0.1, 0.2, 0.3)).export(mesh_path)
        T, rng = 5, np.random.default_rng(0)
        T_world_object = rot_tl_to_tf_mat(axis_angle_to_matrix(rng.normal(0, 1, (T, 3))), rng.normal(0, 0.3, (T, 3)))

        # TACO: a world pose per hand frame
        (tmp_path / "taco").mkdir()
        frames = {
            f"{i + 1:05d}": {"hand_pose": _Tensor(np.zeros(48)), "hand_trans": _Tensor(np.zeros(3))} for i in range(T)
        }
        (tmp_path / "taco/right_hand.pkl").write_bytes(pickle.dumps(frames))
        (tmp_path / "taco/right_hand_shape.pkl").write_bytes(pickle.dumps({"hand_shape": _Tensor(np.zeros(10))}))
        np.save(tmp_path / "taco/tool_001.npy", T_world_object.astype(np.float32))
        monkeypatch.setattr(taco, "clip_dir", lambda clip: tmp_path / "taco")
        monkeypatch.setattr(taco, "object_files", lambda clip: [(mesh_path, tmp_path / "taco/tool_001.npy")])
        assert taco.load_clip("(a, b, c)/0001", device="cpu")[1] == []
        ((mesh, pose),) = taco.load_clip("(a, b, c)/0001", device="cpu", objects=True)[1]
        np.testing.assert_allclose(mesh.extents, [0.1, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(pose7_to_tf_mat(pose), T_world_object, atol=1e-5)

        # GigaHands: PyTorch3D keyframes (`v @ R`) at video frames 11 and 13; hand rows at the hands' frames 10-13, 15
        (tmp_path / "gigahands/params").mkdir(parents=True)
        (tmp_path / "gigahands/keypoints_3d/000").mkdir(parents=True)
        (tmp_path / "gigahands/keypoints_3d/000/chosen_frames_left.json").write_text("[10, 11, 12]")
        (tmp_path / "gigahands/keypoints_3d/000/chosen_frames_right.json").write_text("[12, 13, 15]")
        params = {"poses": np.zeros((T, 48)).tolist(), "shapes": [[0.0] * 10], "Rh": np.zeros((T, 3)).tolist()}
        sides = {"right": {**params, "Th": params["Rh"]}, "left": {**params, "Th": np.full((T, 3), 0.3).tolist()}}
        (tmp_path / "gigahands/params/000.json").write_text(json.dumps(sides))
        angles, t = np.array([0.4, 1.0]), np.array([[0.1, 0.2, 0.3], [0.3, 0.0, 0.5]])  # turns about z, positions
        keyframes = {
            f"{f:06d}": {"mesh_translation": [t[i].tolist()], "mesh_rotation": [np.cos(a / 2), 0, 0, np.sin(a / 2)]}
            for i, (f, a) in enumerate(zip((11, 13), angles))
        }
        (tmp_path / "gigahands/pose.json").write_text(json.dumps(keyframes))
        monkeypatch.setattr(gigahands, "session_dir", lambda session: tmp_path / "gigahands")
        monkeypatch.setattr(gigahands, "object_files", lambda clip: [(mesh_path, tmp_path / "gigahands/pose.json")])
        ((_, pose),) = gigahands.load_clip("p001-a/000", device="cpu", objects=True)[1]
        assert np.isnan(pose[[0, 4]]).all()  # frames 10 and 15: outside its keyframes
        assert np.isfinite(pose[1:4]).all()
        expected = rot_tl_to_tf_mat(
            axis_angle_to_matrix(np.outer(-np.array([angles[0], angles.mean(), angles[1]]), [0, 0, 1])),
            np.stack([t[0], t.mean(0), t[1]]),
        )
        np.testing.assert_allclose(pose7_to_tf_mat(pose[1:4]), expected, atol=1e-5)  # its transpose, slerped
        hands = gigahands.load_clip("p001-a/000", device="cpu", side="both")[0]
        turn = [  # each hand's thumb off its palm: the left model's mirrors the right's
            np.cross(k[0, 5] - k[0, 0], k[0, 17] - k[0, 0]) @ (k[0, 4] - k[0, 0])
            for k in (hands["right"]["keypoints"], hands["left"]["keypoints"])
        ]
        assert turn[0] * turn[1] < 0
        assert len(hands["left"]["keypoints"]) == len(hands["right"]["keypoints"]) == T
        sides["left"]["Th"][1] = [float("nan")] * 3  # as `p017-fastfood/049`'s left hand: the clip keeps its right
        (tmp_path / "gigahands/params/000.json").write_text(json.dumps(sides))
        assert list(gigahands.load_clip("p001-a/000", device="cpu", side="both")[0]) == ["right"]

    def test_objects(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """HOI4D's CAD models posed by `objpose` in the camera's frame; ParaHome's handled parts in its world."""
        monkeypatch.setattr(mano, "DIR", _MANO_ROOT)
        rng = np.random.default_rng(0)

        # HOI4D: a rigid Mug and an articulated Laptop by `center` and intrinsic XYZ Euler angles; frame 11 unposed
        root, mug, laptop = tmp_path / "hoi4d", "ZY1/H1/C2/N13/S1/s1/T1", "ZY1/H1/C3/N2/S1/s1/T1"
        models = root / "HOI4D_CAD_Model_for_release"
        (models / "rigid/Mug").mkdir(parents=True)
        (models / "articulated/Laptop/002/objs").mkdir(parents=True)
        trimesh.creation.box((0.1, 0.08, 0.09)).export(models / "rigid/Mug/013.obj")
        for obj, thickness in (("new-0", 0.01), ("new-1", 0.02)):
            trimesh.creation.box((0.3, 0.2, thickness)).export(models / f"articulated/Laptop/002/objs/{obj}-align.obj")
        screen = {"name": "screen_side", "children": [{"name": "screen_frame", "objs": ["new-0"]}]}
        base = {"name": "base_side", "children": [{"name": "base_frame", "objs": ["new-1"]}]}
        hierarchy = [{"name": "laptop", "children": [screen, base]}]
        (models / "articulated/Laptop/002/result.json").write_text(json.dumps(hierarchy))
        angles, centers = rng.normal(0, 1, (3, 3)), rng.normal(0, 0.3, (3, 3))
        for clip, labels in ((mug, ["Watercup"]), (laptop, ["Laptopkeyboard", "Laptopdisplay"])):
            (root / "handpose_right_hand" / clip).mkdir(parents=True)
            for f in range(3):  # from frame 10, at 15 fps
                hand = {"poseCoeff": np.zeros(48), "trans": np.zeros(3), "beta": np.zeros(10)}
                (root / "handpose_right_hand" / clip / f"{10 + f}.pickle").write_bytes(pickle.dumps(hand))
            parts = {
                f: [
                    {"label": label, "center": dict(zip("xyz", centers[f])), "rotation": dict(zip("xyz", angles[f]))}
                    for label in labels
                ]
                for f in (0, 2)
            }
            (root / "objpose" / clip).parent.mkdir(parents=True, exist_ok=True)
            (root / "objpose" / f"{clip}.json").write_text(
                json.dumps({10 + f: {"dataList": p} for f, p in parts.items()})
            )
        monkeypatch.setattr(hoi4d, "data_dir", lambda: root)
        monkeypatch.setattr(hoi4d, "objects_dir", lambda: root)
        assert hoi4d.load_clip(mug, device="cpu")[1] == []  # objects only when asked for
        _, ((mesh, T_camera_mug),) = hoi4d.load_clip(mug, device="cpu", objects=True)
        np.testing.assert_allclose(mesh.extents, (0.1, 0.08, 0.09), atol=1e-6)
        T_expected = np.tile(np.eye(4), (3, 1, 1))
        for i in range(3):  # intrinsic X, Y, Z: each turn about the axis the ones before moved
            T_expected[:, :3, :3] = T_expected[:, :3, :3] @ axis_angle_to_matrix(angles[:, i, None] * np.eye(3)[i])
        T_expected[:, :3, 3] = centers
        np.testing.assert_allclose(pose7_to_tf_mat(T_camera_mug[[0, 4]]), T_expected[[0, 2]], atol=1e-5)
        assert np.isnan(T_camera_mug[1:4]).all()  # interpolated to 30 fps: frame 11, and the midpoints beside it
        _, tracks = hoi4d.load_clip(laptop, device="cpu", objects=True)
        assert [round(float(m.extents[2]), 3) for m, _ in tracks] == [0.02, 0.01]  # keyboard: `base_frame`; display
        np.testing.assert_allclose(tracks[0][1], tracks[1][1], atol=1e-6)

        # ParaHome: the parts that move and that a fingertip comes within 3 cm of; a frame without the cup is NaN
        joints = rng.normal(0, 1, (4, 73, 3)).astype(np.float32)
        joints[:, 48 + parahome.KEYPOINTS[4]] = (1.0, 0.0, 0.0)  # the thumb's tip
        (tmp_path / "parahome/seq/s1").mkdir(parents=True)
        (tmp_path / "parahome/seq/s1/joint_positions.pkl").write_bytes(pickle.dumps(joints))
        frames = {}
        for f in range(4):
            T_cup, T_bowl, T_desk = np.eye(4), np.eye(4), np.eye(4)
            T_cup[:3, 3], T_bowl[:3, 3], T_desk[:3, 3] = (1.06, 0.1 * f, 0.0), (5.0, 0.1 * f, 0.0), (0.94, 0.0, 0.0)
            frames[f] = {"bowl_base": T_bowl, "desk_base": T_desk, **({"cup_base": T_cup} if f != 2 else {})}
        (tmp_path / "parahome/seq/s1/object_transformations.pkl").write_bytes(pickle.dumps(frames))
        for obj in ("bowl", "cup", "desk"):  # a 5 cm sphere each
            (tmp_path / f"parahome/scan/{obj}/simplified").mkdir(parents=True)
            trimesh.creation.icosphere(3, 0.05).export(tmp_path / f"parahome/scan/{obj}/simplified/base.obj")
        monkeypatch.setattr(parahome, "seq_dir", lambda: tmp_path / "parahome/seq")
        monkeypatch.setattr(parahome, "scan_dir", lambda: tmp_path / "parahome/scan")
        _, ((mesh, T_world_cup),) = parahome.load_clip("s1", device="cpu", objects=True)  # the cup only
        np.testing.assert_allclose(
            T_world_cup[[0, 1, 3], :3], [[1.06, 0, 0], [1.06, 0.1, 0], [1.06, 0.3, 0]], atol=1e-6
        )
        assert np.isnan(T_world_cup[2]).all()

    def test_dexterhand(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        """DexterHand: the left hand posed unturned, then `R v + t`; every 2nd frame, to its sequence's end."""
        monkeypatch.setattr(mano, "DIR", _MANO_ROOT)
        rng, n, invalid = np.random.default_rng(0), 10, [-1000.0] * 3
        rot, trans, t_object = rng.normal(0, 0.5, (n, 3)), rng.normal(0, 0.1, (n, 3)), rng.normal(0, 0.1, (n, 3))
        t_object[4] = invalid  # unseen
        q_xyzw = rng.normal(0, 1, (n, 4))
        q_xyzw /= np.linalg.norm(q_xyzw, axis=1, keepdims=True)
        meta = {"index_init_frame": [0, 8], "invalid_point_value": np.array(invalid), "object_class": "Cuboid"}
        meta["object_size"] = [0.15, 0.04, 0.04]
        arrays = {
            "hand_poses": rng.normal(0, 0.3, (n, 45)),
            "hand_shapes": np.repeat(rng.normal(0, 0.5, (1, 10)), n, 0),
        }
        arrays.update(object_translations=t_object, object_orientations_quat_xyzw=q_xyzw, metadata=np.array(meta))
        for session, (r, t) in {"a_00": (np.zeros((n, 3)), np.zeros((n, 3))), "b_00": (rot, trans)}.items():
            np.savez(tmp_path / f"{session}-fps_60.npz", hand_orientations_axis_angle=r, hand_translations=t, **arrays)
        monkeypatch.setattr(dexterhand, "data_dir", lambda: tmp_path)
        assert dexterhand.clip_names() == ["a_00_0", "a_00_8", "b_00_0", "b_00_8"]
        with pytest.raises(ValueError, match="right hand"):
            dexterhand.load_clip("b_00_2", device="cpu")
        unturned = dexterhand.load_clip("a_00_2", device="cpu", side="left")[0]["left"]["keypoints"]
        hands, ((mesh, pose),) = dexterhand.load_clip("b_00_2", device="cpu", objects=True, side="left")
        R = axis_angle_to_matrix(rot[2:8:2])  # frames 2, 4, 6: the next sequence starts at 8
        expected = unturned @ np.swapaxes(R, 1, 2) + trans[2:8:2, None]
        np.testing.assert_allclose(hands["left"]["keypoints"], expected, atol=1e-5)
        np.testing.assert_allclose(quaternion_to_matrix(hands["left"]["q_wxyz_world_wrist"]), R, atol=1e-5)
        np.testing.assert_allclose(mesh.extents, [0.15, 0.04, 0.04], atol=1e-9)
        assert np.isnan(pose[1]).all()
        np.testing.assert_allclose(pose[[0, 2], :3], t_object[[2, 6]], atol=1e-6)
        np.testing.assert_allclose(np.abs((pose[[0, 2], 3:] * q_xyzw[[2, 6]][:, [3, 0, 1, 2]]).sum(-1)), 1, atol=1e-5)
