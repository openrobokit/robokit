"""Load interactions (SMPL-X body and hands, held objects, finger contacts) of five datasets into `FullBodyClip`."""

import json
import pickle
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

import numpy as np
import trimesh

from robokit.assets.body_models import smplx as smplx_assets
from robokit.assets.datasets import grab, himo, hoi_m3, parahome, trumans
from robokit.geom import WarpScene
from robokit.geom.nearest_points import nearest_point_distances
from robokit.helpers.full_body_retargeting.clip import (
    CONTACT_MANO_INDICES,
    HANDS,
    FullBodyClip,
    HandTrack,
    SceneGeometry,
    mano_index,
)
from robokit.smplx import (
    SMPLX_JOINT_NAMES,
    SMPLX_STATIC_LANDMARK_NAMES,
    BodyModelSpecTensors,
    BodyModelState,
    body_lbs_warp,
    load_smplx,
)
from robokit.xform.numpy import (
    axis_angle_to_matrix,
    euler_angles_to_matrix,
    matrix_to_quaternion,
    quaternion_multiply,
    rotation_between_vectors,
    tf_mat_to_pose7,
)


DATASETS = {  # each one's world up
    "parahome": (0.0, 0.0, 1.0),
    "grab": (0.0, 0.0, 1.0),
    "himo": (0.0, 1.0, 0.0),
    "trumans": (0.0, 1.0, 0.0),
    "hoi_m3": (0.0, 1.0, 0.0),
}
FPS = 30  # every dataset's rate (GRAB's 120 fps: every fourth frame)
CONTACT_DISTANCE = 0.025
# ParaHome's mocap hands in MANO-21 order: its joints from 48 (right) and 23 (left)
NATIVE_MANO21 = {
    side: tuple(start + i for i in (0, 1, 22, 23, 24, 18, 19, 20, 21, 14, 15, 16, 17, 10, 11, 12, 13, 6, 7, 8, 9))
    for side, start in (("right", 48), ("left", 23))
}


@dataclass(frozen=True)
class Association:
    """Thresholds that decide which part, if any, each hand engages in a span."""

    graspable_diagonal: float = 0.6
    """m; parts bigger than this are furniture, not grasp targets."""
    num_probe_frames: int = 12
    """Frames sampled per ParaHome annotated span when scoring hand-part proximity."""
    engage_distance: float = 0.05
    """m, maximum hand-to-part association distance for an engaged hand."""
    engage_multi_ratio: float = 0.25
    """Fraction of probe frames with >= 2 touching keypoints."""
    engage_single_ratio: float = 0.5
    """Fraction of probe frames with >= 1 touching keypoint."""
    min_seconds: float = 1.0
    """Shortest hold kept, elsewhere than ParaHome (whose annotations set the spans)."""
    gap_seconds: float = 0.5
    """Shorter breaks in a hold are bridged; a span starts and ends this much before and after its holds."""
    max_seconds: float = 10.0
    """Longer spans are cut into pieces of this length."""
    min_travel: float = 0.05
    """m; a hold whose object moves less is a touch, not a grasp."""


ASSOCIATION = Association()


@dataclass(frozen=True)
class Interval:
    """One interaction: a frame span of a dataset's sequence, with a target part per engaged hand."""

    dataset: str  # one of `DATASETS`
    sequence: str  # "s1", "s1_apple_eat_1", "S01T001", "2023-01-14@22-06-10", "bedroom_data01_person0"
    start: int  # inclusive, in 30 fps frames
    end: int  # exclusive
    text: str  # the action annotation, if any
    parts: Dict[str, str] = field(default_factory=dict)
    distances: Dict[str, float] = field(default_factory=dict)

    @property
    def sides(self) -> List[str]:
        return [side for side in HANDS if side in self.parts]

    @property
    def label(self) -> str:
        parts = "+".join(f"{side[0].upper()}:{self.parts[side]}" for side in self.sides)
        return f"{parts} {self.text}"


class _Capture(NamedTuple):
    """A sequence at 30 fps in its dataset's world: SMPL-X fits, object poses (NaN where unseen), annotations."""

    gender: str
    betas: np.ndarray  # (1, num_betas)
    full_pose: np.ndarray  # (frames, 55, 3) axis-angle
    transl: np.ndarray  # (frames, 3)
    objects: Dict[str, np.ndarray]  # (frames, 4, 4) float32
    annotations: List[Tuple[int, int, str]]


class _Candidate(NamedTuple):
    part: str
    score: float
    distance: float
    multi_ratio: float
    single_ratio: float


@lru_cache(maxsize=8)
def _read_pickle(path: Path) -> Any:
    return pickle.loads(path.read_bytes())


@lru_cache(maxsize=64)
def object_mesh(dataset: str, name: str) -> trimesh.Trimesh:
    """Return a dataset object's mesh, in metres in its own frame (shared: copy it before changing it).

    Example:
        >>> object_mesh("parahome", "cup").is_watertight  # doctest: +SKIP
        True
    """
    path = {
        "parahome": lambda: parahome.mesh_dir() / f"{name}.obj",
        "grab": lambda: grab.data_dir() / "object_meshes" / f"{name}.ply",
        "himo": lambda: himo.data_dir() / "object_mesh" / f"{name}.obj",
        "trumans": lambda: trumans.release_dir() / "Object_all" / "Object_mesh" / f"{name}.obj",
        "hoi_m3": lambda: hoi_m3.DIR / "scanned_object" / name / f"{name}_simplified_transformed.obj",
    }[dataset]()
    mesh = trimesh.load(str(path), force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    return mesh


@lru_cache(maxsize=2)
def _model_tensors(gender: str, num_betas: int, device: str) -> BodyModelSpecTensors:
    paths = {"male": smplx_assets.MALE_NPZ_PATH, "female": smplx_assets.FEMALE_NPZ_PATH}
    spec = load_smplx(str(paths.get(gender, smplx_assets.NEUTRAL_NPZ_PATH)), gender, num_betas=num_betas)  # type: ignore[arg-type]
    return BodyModelSpecTensors(spec=spec, device=device)


def sequences(dataset: str) -> List[str]:
    """Return a dataset's sequences, each a subject's take (HOI-M3: a person's, of the captures fetched).

    Example:
        >>> sequences("parahome")[:2]  # doctest: +SKIP
        ['s1', 's2']
    """
    if dataset == "parahome":
        return sorted((p.name for p in (parahome.data_root() / "seq").iterdir()), key=lambda s: int(s[1:]))
    if dataset == "grab":
        subjects = sorted(grab.data_dir().glob("s[0-9]*"), key=lambda p: int(p.name[1:]))
        return [f"{s.name}_{p.stem}" for s in subjects for p in sorted(s.glob("*.npz"))]
    if dataset == "himo":
        return sorted(p.stem for p in (himo.data_dir() / "smplx").glob("*.npz"))
    if dataset == "trumans":
        pkls = (trumans.release_dir(["smplx_result/"]) / "smplx_result").glob("*_smplx_results.pkl")
        return sorted(p.name.removesuffix("_smplx_results.pkl") for p in pkls)
    if dataset == "hoi_m3":
        return sorted(p.stem for p in (hoi_m3.DIR / "smplx_with_distortion").glob("*_person[0-9]*.npz"))
    raise ValueError(f"unknown dataset {dataset!r}; one of {list(DATASETS)}")


@lru_cache(maxsize=2)
def _read(dataset: str, sequence: str) -> _Capture:
    """Read a sequence's SMPL-X fits, object poses and annotations, at 30 fps in its dataset's world."""
    objects: Dict[str, np.ndarray] = {}
    annotations: List[Tuple[int, int, str]] = []

    def matrices(R: np.ndarray, t: np.ndarray) -> np.ndarray:
        M = np.zeros((len(t), 4, 4), np.float32)
        M[:, :3, :3], M[:, :3, 3], M[:, 3, 3] = R, t, 1.0
        return M

    def pose(parts: Dict[str, np.ndarray], left: str, right: str) -> np.ndarray:
        """SMPL-X's 55 joints from a fit's parts, unrecorded face joints zero."""
        n = len(parts["transl"])
        face = [parts.get(k, np.zeros((n, 3))).reshape(n, 1, 3) for k in ("jaw_pose", "leye_pose", "reye_pose")]
        body = [parts["global_orient"].reshape(n, 1, 3), parts["body_pose"].reshape(n, 21, 3)]
        return np.concatenate([*body, *face, parts[left].reshape(n, 15, 3), parts[right].reshape(n, 15, 3)], 1)

    if dataset == "parahome":
        root = parahome.data_root()
        seq_dir, body_dir = root / "seq" / sequence, root / "smplx_seq" / sequence
        transforms = _read_pickle(seq_dir / "object_transformations.pkl")
        params = _read_pickle(body_dir / "smplx_params.pkl")
        fit = {k: v.cpu().numpy() for k, v in _read_pickle(body_dir / "smplx_pose.pkl").items()}
        n = len(fit["transl"])
        full_pose = np.concatenate(
            [
                fit["global_orient"].reshape(n, 1, 3),
                fit["body_pose"].reshape(n, 21, 3),
                np.zeros((n, 3, 3), np.float32),
                fit["hand_pose"].reshape(n, 30, 3),
            ],
            axis=1,
        )
        for part in sorted({k for frame in transforms.values() for k in frame}):
            objects[part] = np.full((n, 4, 4), np.nan, np.float32)
            for f, frame in transforms.items():
                if part in frame and f < n:
                    objects[part][f] = np.asarray(frame[part], dtype=np.float32)
        for span, text in json.loads((seq_dir / "text_annotation.json").read_text()).items():
            start, end = (int(x) for x in span.split())
            annotations.append((start, end, text))
        gender, betas, transl = str(params["gender"]), params["beta"].cpu().numpy(), fit["transl"]
    elif dataset == "grab":
        subject, take = sequence.split("_", 1)
        data = np.load(grab.data_dir() / subject / f"{take}.npz", allow_pickle=True)
        step = round(float(data["framerate"]) / FPS)
        fit = data["body"].item()["params"]
        full_pose, transl = fit["fullpose"][::step].reshape(-1, 55, 3), fit["transl"][::step]
        for key in ("object", "table"):
            item = data[key].item()
            R = axis_angle_to_matrix(item["params"]["global_orient"][::step])  # GRAB turns row vectors: R transposed
            objects[Path(item[f"{key}_mesh"]).stem] = matrices(np.swapaxes(R, 1, 2), item["params"]["transl"][::step])
        annotations.append((0, len(transl), f"{data['motion_intent']} {data['obj_name']}"))
        gender, betas = str(data["gender"]), np.zeros((1, 10))  # its fits' shape is a template mesh, not betas
    elif dataset == "himo":
        root = himo.data_dir()
        fit = dict(np.load(root / "smplx" / f"{sequence}.npz"))
        full_pose, transl = pose(fit, "lhand_pose", "rhand_pose"), fit["transl"]
        for name, track in np.load(root / "object_pose" / f"{sequence}.npy", allow_pickle=True).item().items():
            objects[name] = matrices(track["rot"], track["transl"])
        annotations.append((0, len(transl), (root / "text" / f"{sequence}.txt").read_text().strip().split("\n")[0]))
        gender, betas = "neutral", fit["betas"].reshape(1, -1)
    elif dataset == "trumans":
        root = trumans.release_dir(["smplx_result/"])
        fit = _read_pickle(root / "smplx_result" / f"{sequence}_smplx_results.pkl")
        full_pose, transl = pose(fit, "left_hand_pose", "right_hand_pose"), fit["transl"]
        tracks = np.load(root / "Object_all" / "Object_pose" / f"{sequence}.npy", allow_pickle=True).item()
        for name, track in tracks.items():
            if (root / "Object_all" / "Object_mesh" / f"{name}.obj").exists():  # (a part without one: unseen)
                R = euler_angles_to_matrix(np.asarray(track["rotation"]), "XYZ")  # Blender's XYZ Euler
                objects[name] = matrices(R, np.asarray(track["location"]))
        for line in (root / "Actions" / f"{sequence}.txt").read_text().splitlines():
            start, end, text = line.split("\t", 2)
            annotations.append((int(start), int(end), text))
        gender, betas = "neutral", np.zeros((1, 10))
    elif dataset == "hoi_m3":
        capture = sequence.rsplit("_", 1)[0]
        root = hoi_m3.data_dir([capture])
        fit = dict(np.load(root / "smplx_with_distortion" / f"{sequence}.npz"))
        full_pose, transl = pose(fit, "left_hand_pose", "right_hand_pose"), fit["transl"]
        poses = np.load(root / "object_with_distortion" / f"{capture}_object.npz", allow_pickle=True)
        entries, rows = poses["object_params"], fit["frame_ids"] - int(poses["mg_start"])  # entry 0: frame `mg_start`
        for name in sorted({k for entry in entries for k in entry}):
            objects[name] = np.full((len(transl), 4, 4), np.nan, np.float32)
            for f, row in enumerate(rows):
                if 0 <= row < len(entries) and name in entries[row]:
                    R, t = (np.asarray(entries[row][name][k], float) for k in ("object_R", "object_T"))
                    objects[name][f] = matrices(R[None], t[None])[0]
        gender, betas = "neutral", fit["betas"][:1]
    else:
        raise ValueError(f"unknown dataset {dataset!r}; one of {list(DATASETS)}")
    return _Capture(
        gender=gender,
        betas=np.asarray(betas, np.float32).reshape(1, -1),
        full_pose=np.asarray(full_pose, np.float32),
        transl=np.asarray(transl, np.float32),
        objects=objects,
        annotations=annotations,
    )


def _skin(dataset: str, capture: _Capture, frames: np.ndarray, device: str) -> Tuple[np.ndarray, np.ndarray]:
    """SMPL-X joints `(F, 55, 7)` and landmarks `(F, L, 3)` of `frames`, turned so the dataset's up is +z."""
    spec_tensors = _model_tensors(capture.gender, capture.betas.shape[1], device)
    joints, landmarks = [], []
    for k in range(0, len(frames), 4096):  # (memory: every vertex of every frame)
        rows = frames[k : k + 4096]
        state = BodyModelState(
            betas=np.repeat(capture.betas, len(rows), axis=0),
            full_pose_aa=capture.full_pose[rows],
            transl=capture.transl[rows],
        )
        out = body_lbs_warp(spec_tensors, state, return_landmarks=True)
        joints.append(out["T_world_joint"].numpy())
        landmarks.append(out["landmarks"].numpy())
    T_native_joint, points = np.concatenate(joints), np.concatenate(landmarks)
    if DATASETS[dataset] != (0.0, 0.0, 1.0):
        R = rotation_between_vectors(np.asarray(DATASETS[dataset]), np.array([0.0, 0.0, 1.0])).astype(np.float32)
        T_native_joint[..., :3] = T_native_joint[..., :3] @ R.T
        T_native_joint[..., 3:] = quaternion_multiply(matrix_to_quaternion(R), T_native_joint[..., 3:])
        points = points @ R.T
    return T_native_joint, points


def _objects_up(dataset: str, M: np.ndarray) -> np.ndarray:
    """Object transforms `(..., 4, 4)` turned so the dataset's up is +z."""
    if DATASETS[dataset] == (0.0, 0.0, 1.0):
        return M
    R = np.eye(4, dtype=np.float32)
    R[:3, :3] = rotation_between_vectors(np.asarray(DATASETS[dataset]), np.array([0.0, 0.0, 1.0]))
    return (R @ M).astype(np.float32)


def find_intervals(dataset: str, sequence: str, device: str = "cuda:0") -> List[Interval]:
    """Find a sequence's interactions: ParaHome's annotated spans, elsewhere fingertip holds on moving objects.

    Args:
        dataset: One of `DATASETS`.
        sequence: One of `sequences(dataset)`.
        device: Warp device for the SMPL-X linear blend skinning (not ParaHome's).

    Returns:
        Intervals with at least one engaged hand, in time order.
    """
    intervals = []
    if dataset == "parahome":
        seq_dir = parahome.data_root() / "seq" / sequence
        annotations = json.loads((seq_dir / "text_annotation.json").read_text())
        joints = _read_pickle(seq_dir / "joint_positions.pkl")
        transforms = _read_pickle(seq_dir / "object_transformations.pkl")

        vertices: Dict[str, np.ndarray] = {}
        for part in sorted({k for frame in transforms.values() for k in frame}):
            mesh = object_mesh(dataset, part)
            if float(np.linalg.norm(mesh.extents)) <= ASSOCIATION.graspable_diagonal:
                vertices[part] = np.asarray(mesh.vertices, dtype=np.float32)

        slots = {side: np.asarray(NATIVE_MANO21[side])[np.asarray(CONTACT_MANO_INDICES)] for side in HANDS}
        for span, text in annotations.items():
            start, end = (int(x) for x in span.split())
            end = min(end, len(joints))
            if end - start < FPS:
                continue
            step = max(1, (end - start) // ASSOCIATION.num_probe_frames)
            probes = [f for f in range(start, end, step) if f in transforms]
            best: Dict[str, _Candidate] = {}
            for part, part_vertices in vertices.items():
                frames = [f for f in probes if part in transforms[f]]
                if len(frames) < len(probes) // 2 or not frames:
                    continue
                for side, rows in slots.items():
                    points_part = []
                    for frame in frames:
                        T_world_part = np.asarray(transforms[frame][part], dtype=np.float32)
                        points_part.append((joints[frame, rows] - T_world_part[:3, 3]) @ T_world_part[:3, :3])
                    distance = nearest_point_distances(np.concatenate(points_part), part_vertices)
                    distance = distance.reshape(len(frames), -1)
                    multi_distance = float(np.median(np.sort(distance, axis=1)[:, :3].mean(axis=1)))
                    single_distance = float(np.median(distance.min(axis=1)))
                    contact_count = (distance < CONTACT_DISTANCE).sum(axis=1)
                    multi_ratio = float(np.mean(contact_count >= 2))
                    single_ratio = float(np.mean(contact_count >= 1))
                    # single-point contact counts, at a one-contact-distance penalty over multi-point
                    association_distance = min(multi_distance, single_distance + CONTACT_DISTANCE)
                    score = association_distance + 0.5 * CONTACT_DISTANCE * (1.0 - multi_ratio)
                    if side not in best or score < best[side].score:
                        best[side] = _Candidate(part, score, association_distance, multi_ratio, single_ratio)
            engaged = {
                side: candidate
                for side, candidate in best.items()
                if candidate.distance <= ASSOCIATION.engage_distance
                and (
                    candidate.multi_ratio >= ASSOCIATION.engage_multi_ratio
                    or candidate.single_ratio >= ASSOCIATION.engage_single_ratio
                )
            }
            if engaged:
                parts = {side: candidate.part for side, candidate in engaged.items()}
                distances = {side: candidate.distance for side, candidate in engaged.items()}
                intervals.append(Interval(dataset, sequence, start, end, text, parts, distances))
        return intervals

    # --- holds: per hand and object, frames with >= 2 fingertip slots within the contact distance ---
    capture = _read(dataset, sequence)
    n = len(capture.transl)
    T_native_joint, landmarks = _skin(dataset, capture, np.arange(n), device)
    tips = {}
    for side in HANDS:
        joint_indices, tip_indices = mano_index(side)
        tips[side] = np.stack(
            [
                landmarks[:, tip_indices[i]] if joint_indices[i] < 0 else T_native_joint[:, joint_indices[i], :3]
                for i in CONTACT_MANO_INDICES
            ],
            axis=1,
        )
    gap, pad = round(ASSOCIATION.gap_seconds * FPS), round(ASSOCIATION.gap_seconds * FPS)
    holds = []  # (start, end, side, part, median distance)
    for part, M in capture.objects.items():
        mesh = object_mesh(dataset, part)
        if float(np.linalg.norm(mesh.extents)) > ASSOCIATION.graspable_diagonal:
            continue
        M = _objects_up(dataset, M)
        seen = np.flatnonzero(~np.isnan(M[:, 0, 0]))
        mesh_vertices = np.asarray(mesh.vertices, dtype=np.float32)
        for side in HANDS:
            points = np.einsum("fji,fsj->fsi", M[seen, :3, :3], tips[side][seen] - M[seen, None, :3, 3])
            distance = np.full((n, len(CONTACT_MANO_INDICES)), np.inf, np.float32)
            distance[seen] = nearest_point_distances(points, mesh_vertices, device).reshape(len(seen), -1)
            held = (distance < CONTACT_DISTANCE).sum(axis=1) >= 2
            edges = np.flatnonzero(np.diff(np.r_[False, held, False])).reshape(-1, 2)
            runs: List[List[int]] = []
            for a, b in edges:  # breaks shorter than `gap` bridged
                if runs and a - runs[-1][1] < gap:
                    runs[-1][1] = b
                else:
                    runs.append([a, b])
            for a, b in runs:
                travel = np.linalg.norm(M[a:b, :3, 3] - M[a, :3, 3], axis=1)
                if b - a >= ASSOCIATION.min_seconds * FPS and np.nanmax(travel) >= ASSOCIATION.min_travel:
                    holds.append((a, b, side, part, float(np.median(distance[a:b][held[a:b]].min(axis=1)))))

    # --- spans: holds merged, padded, cut into pieces; each hand's part the one it holds longest, a second or more ---
    spans: List[List[int]] = []
    for a, b, *_ in sorted(holds):
        if spans and a < spans[-1][1] + gap:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    length, shortest = round(ASSOCIATION.max_seconds * FPS), round(ASSOCIATION.min_seconds * FPS)
    for a, b in spans:
        a, b = max(0, a - pad), min(n, b + pad)
        for start in range(a, b, length):
            end = min(b, start + length)
            if end - start < shortest:
                continue
            parts, distances = {}, {}
            for side in HANDS:
                mine = [(min(end, h[1]) - max(start, h[0]), h) for h in holds if h[2] == side]
                overlap, hold = max(mine, default=(0, None))
                if hold is not None and overlap >= shortest:  # (a brief touch leaves the hand free)
                    parts[side], distances[side] = hold[3], hold[4]
            if not parts:
                continue
            overlaps = [(min(end, e) - max(start, s), text) for s, e, text in capture.annotations]
            overlap, text = max(overlaps, default=(0, ""))
            intervals.append(Interval(dataset, sequence, start, end, text if overlap > 0 else "", parts, distances))
    return intervals


def load_clip(
    interval: Interval, device: str = "cuda:0", load_scene: bool = False, target_height: float = 1.32
) -> FullBodyClip:
    """Load one interval, its hand tracks, and optionally the room.

    Args:
        interval: An interaction of `find_intervals`.
        device: Warp device for the SMPL-X linear blend skinning.
        load_scene: Also load the untouched room parts.
        target_height: Robot height in metres that sets the world scale (default: G1).

    Returns:
        Clip with z up and the subject floored at z = 0 in both worlds.

    Example:
        >>> interval = find_intervals("grab", "s1_apple_eat_1")[0]  # doctest: +SKIP
        >>> load_clip(interval).object_names  # doctest: +SKIP
        ['apple']
    """
    capture = _read(interval.dataset, interval.sequence)
    targets = set(interval.parts.values())
    end = min(interval.end, len(capture.transl))
    present = np.ones(len(capture.transl), dtype=bool)
    for part in targets:
        present &= ~np.isnan(capture.objects[part][:, 0, 0]) if part in capture.objects else False
    frames = [f for f in range(interval.start, end) if present[f]]
    if not frames:
        raise ValueError(f"{sorted(targets)} are not all present for any frame of the span")
    num_frames = len(frames)
    frame_rows = np.asarray(frames)
    T_native_joint, landmarks = _skin(interval.dataset, capture, frame_rows, device)
    spec_tensors = _model_tensors(capture.gender, capture.betas.shape[1], device)

    foot_indices = [
        SMPLX_STATIC_LANDMARK_NAMES.index(n) for n in ["left_heel", "right_heel", "left_big_toe", "right_big_toe"]
    ]
    floor_z = float(landmarks[:, foot_indices, 2].min())
    tpose = BodyModelState(
        betas=capture.betas,
        full_pose_aa=np.zeros((1, 55, 3), dtype=np.float32),
        transl=np.zeros((1, 3), dtype=np.float32),
    )
    tpose_vertices = body_lbs_warp(spec_tensors, tpose, return_landmarks=False)["vertices"].numpy()[0]
    height = float(tpose_vertices[:, 1].max() - tpose_vertices[:, 1].min())
    scale = target_height / height

    joints = T_native_joint[..., :3] - [0.0, 0.0, floor_z]
    landmarks = landmarks - [0.0, 0.0, floor_z]

    track_cache: Dict[str, Tuple[trimesh.Trimesh, np.ndarray, np.ndarray, np.ndarray]] = {}

    def object_tracks(part: str) -> Tuple[trimesh.Trimesh, np.ndarray, np.ndarray, np.ndarray]:
        if part in track_cache:  # both hands often grasp the same part; load it once
            return track_cache[part]
        mesh = object_mesh(interval.dataset, part).copy()
        matrices = _objects_up(interval.dataset, capture.objects[part][frame_rows])
        T_native_object = tf_mat_to_pose7(matrices)
        T_native_object[:, 2] -= floor_z
        T_world_object = T_native_object.copy()
        T_world_object[:, :3] *= scale
        track_cache[part] = (mesh, T_native_object, T_world_object, matrices[:, :3, :3])
        return track_cache[part]

    slots = np.asarray(CONTACT_MANO_INDICES)
    tracks: Dict[str, HandTrack] = {}
    for side in HANDS:
        joint_indices, tip_indices = mano_index(side)
        mano = np.stack(
            [landmarks[:, tip] if joint < 0 else joints[:, joint] for joint, tip in zip(joint_indices, tip_indices)],
            axis=1,
        ).astype(np.float32)
        wrist = SMPLX_JOINT_NAMES.index(f"{side}_wrist")
        wrist_position = joints[:, wrist].astype(np.float32)
        q_wxyz_world_wrist = T_native_joint[:, wrist, 3:].astype(np.float32)
        if side in interval.parts:
            part = interval.parts[side]
            mesh, T_native_object, T_world_object, R_world_object = object_tracks(part)
            points_object = np.einsum(
                "fij,fsj->fsi", np.swapaxes(R_world_object, 1, 2), mano[:, slots] - T_native_object[:, None, :3]
            )
            distance, normals_object, closest = (
                a.numpy().reshape(num_frames, len(slots), -1)
                for a in WarpScene(1, "cpu").add("mesh", [mesh]).query_sdf(points_object)
            )
            mask = np.abs(distance[..., 0]) < CONTACT_DISTANCE
            points_native = np.einsum("fij,fsj->fsi", R_world_object, closest) + T_native_object[:, None, :3]
            object_name, object_mesh_ = part, mesh
            contact_points = (points_native * mask[..., None]).astype(np.float32)
            contact_normals = (np.einsum("fij,fsj->fsi", R_world_object, normals_object) * mask[..., None]).astype(
                np.float32
            )
        else:
            T_native_object = np.concatenate([wrist_position, q_wxyz_world_wrist], axis=1)
            T_world_object = T_native_object.copy()
            T_world_object[:, :3] *= scale
            object_name, object_mesh_ = None, None
            mask = np.zeros((num_frames, len(slots)), dtype=bool)
            contact_points = np.zeros((num_frames, len(slots), 3), dtype=np.float32)
            contact_normals = np.zeros((num_frames, len(slots), 3), dtype=np.float32)
        tracks[side] = HandTrack(
            mano=mano,
            q_wxyz_world_wrist=q_wxyz_world_wrist,
            object_name=object_name,
            object_mesh=object_mesh_,
            T_native_object=T_native_object,
            T_world_object=T_world_object,
            contact_points=contact_points,
            contact_normals=contact_normals,
            contact_mask=mask,
        )

    scene = None
    if load_scene:
        names, meshes, T_world_parts = [], [], []
        for part in sorted(set(capture.objects) - targets):
            matrices = capture.objects[part][frame_rows]
            if np.isnan(matrices[:, 0, 0]).any():
                continue
            T_world_part = tf_mat_to_pose7(_objects_up(interval.dataset, matrices))
            T_world_part[:, :3] = (T_world_part[:, :3] - [0.0, 0.0, floor_z]) * scale
            part_mesh = object_mesh(interval.dataset, part).copy()
            part_mesh.apply_scale(scale)
            names.append(part)
            meshes.append(part_mesh)
            T_world_parts.append(T_world_part)
        stacked = np.stack(T_world_parts) if T_world_parts else np.zeros((0, num_frames, 7), dtype=np.float32)
        scene = SceneGeometry(
            names=names,
            meshes=meshes,
            T_world_part=stacked,
            static=np.ptp(stacked, axis=1).max(axis=-1) < 1e-6 if names else np.zeros(0, dtype=bool),
        )

    return FullBodyClip(
        T_native_human=np.concatenate([joints, T_native_joint[..., 3:]], axis=-1).astype(np.float32),
        human_height=height,
        scale=scale,
        fps=FPS,
        hands=tracks,
        scene=scene,
        frame_indices=frame_rows,
    )


__all__ = [
    "DATASETS",
    "Interval",
    "find_intervals",
    "load_clip",
    "object_mesh",
    "sequences",
]
