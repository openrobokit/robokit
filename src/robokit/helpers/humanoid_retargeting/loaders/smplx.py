"""Load AMASS-style SMPL-X and SMPL+H motions as ordered transform arrays."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from robokit.assets.body_models import get_body_models_dir
from robokit.smplx import (
    BodyModelSpec,
    BodyModelSpecTensors,
    BodyModelState,
    Gender,
    body_fk_warp,
    body_lbs_warp,
    from_amass_dict,
    load_smplh,
    load_smplx,
)
from robokit.utils.warp_utils import resolve_device
from robokit.xform.numpy import matrix_to_quaternion, quaternion_raw_multiply


_VALID_GENDERS = ("neutral", "male", "female")
_spec_cache: Dict[Tuple[str, Gender, str, Optional[int]], BodyModelSpec] = {}


def _coerce_gender(gender: str) -> Gender:
    assert gender in _VALID_GENDERS, f"unknown gender {gender!r}; expected one of {_VALID_GENDERS}"
    return gender  # type: ignore[return-value]


def _get_spec(
    smplx_body_model_path: str, gender: Gender, model: str = "smplx", num_betas: Optional[int] = None
) -> BodyModelSpec:
    key = (smplx_body_model_path, gender, model, num_betas)
    if key not in _spec_cache:
        path = f"{smplx_body_model_path.rstrip('/')}/{model}/{model.upper()}_{gender.upper()}.npz"
        load, default = (load_smplh, 16) if model == "smplh" else (load_smplx, 10)  # (AMASS's SMPL+H fits use 16)
        _spec_cache[key] = load(path, gender=gender, num_betas=num_betas or default)
    return _spec_cache[key]


def _compute_tpose_height(spec: BodyModelSpec, betas_trimmed: Any, device: str) -> float:
    """T-pose mesh Y-extent in meters (SMPL-Anthropometry convention). Warp LBS, no torch."""
    betas_np = np.ascontiguousarray(np.asarray(betas_trimmed, dtype=np.float32).reshape(1, -1))
    tpose_state = BodyModelState(
        betas=betas_np,
        full_pose_aa=np.zeros((1, len(spec.joint_names), 3), dtype=np.float32),
        transl=np.zeros((1, 3), dtype=np.float32),
    )
    spec_tensors = BodyModelSpecTensors(spec=spec, device=device)
    verts = body_lbs_warp(spec_tensors, tpose_state, return_landmarks=False)["vertices"].numpy()[0]
    return float(verts[:, 1].max() - verts[:, 1].min())


@dataclass(frozen=True)
class SmplxMotion:
    """Loaded motion payload: raw NPZ + spec + state + posed vertices/joints."""

    raw: Dict[str, Any]
    spec: BodyModelSpec
    state: BodyModelState
    vertices: np.ndarray
    """`[N, V, 3]` posed mesh vertices in world coordinates."""
    joints: np.ndarray
    """`[N, J, 3]` posed skeletal joints in world coordinates."""
    T_world_joint_xyz_wxyz: np.ndarray
    """`[N, J, 7]` per-joint world pose in `wp_vec7` layout (xyz + wxyz)."""
    human_height: float
    """T-pose mesh Y-extent in meters."""
    device: str

    @property
    def num_frames(self) -> int:
        return int(self.state.full_pose_aa.shape[0])

    @property
    def mocap_frame_rate(self) -> float:
        # AMASS uses `mocap_framerate`; other sources use the underscored form; default to 60 fps.
        for key in ("mocap_frame_rate", "mocap_framerate"):
            if key in self.raw:
                return float(np.asarray(self.raw[key]).item())
        return 60.0

    @property
    def faces(self) -> np.ndarray:
        return self.spec.faces


def load_smplx_file(
    smplx_file: Union[str, Path, Dict[str, Any]],
    smplx_body_model_path: Optional[str] = None,
    device: Optional[str] = None,
    compute_vertices: bool = True,
    model: Literal["smplx", "smplh"] = "smplx",
    y_up: bool = False,  # a Y-up fit, floor anywhere (AIST++'s), to AMASS's Z-up with its feet on z = 0
    num_betas: Optional[int] = None,  # the shape components the fit used; None: 10 (SMPL-X), 16 (SMPL+H)
) -> SmplxMotion:
    """Load an AMASS-style SMPL-X or SMPL+H NPZ (or its arrays) with GPU LBS, or FK only (`compute_vertices=False`).

    >>> # xdoctest: +SKIP  (needs the SMPL+H models)
    >>> clip = {"poses": np.zeros((2, 156)), "trans": np.zeros((2, 3)), "betas": np.zeros(16), "gender": "male"}
    >>> load_smplx_file(clip, model="smplh", compute_vertices=False).T_world_joint_xyz_wxyz.shape
    (2, 52, 7)
    """
    smplx_body_model_path = smplx_body_model_path or str(get_body_models_dir())
    device = str(resolve_device(device))
    raw = dict(smplx_file) if isinstance(smplx_file, dict) else dict(np.load(smplx_file, allow_pickle=True))
    gender = np.asarray(raw.get("gender", "neutral")).item()  # AMASS stores str or bytes
    gender = _coerce_gender(gender.decode() if isinstance(gender, bytes) else str(gender))
    spec = _get_spec(smplx_body_model_path, gender, model, num_betas)

    state = from_amass_dict(raw, spec)

    spec_tensors = BodyModelSpecTensors(spec=spec, device=device)
    if compute_vertices:
        out = body_lbs_warp(spec_tensors, state, return_landmarks=False)
        vertices = out["vertices"].numpy()
        T_np = out["T_world_joint"].numpy()
    else:
        T_np = body_fk_warp(spec_tensors, state).numpy()
        vertices = np.empty((0, 0, 3), dtype=np.float32)
    if (
        y_up
    ):  # rotate the world about x, then lift the lowest joints' 5th percentile to their rest height over the soles
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
        q_wxyz = quaternion_raw_multiply(matrix_to_quaternion(R), T_np[..., 3:])
        T_np = np.concatenate([T_np[..., :3] @ R.T, q_wxyz], axis=-1).astype(np.float32)
        rest_z = (spec.J_regressor @ spec.v_template)[:, 1].min() - spec.v_template[:, 1].min()
        lift = np.array([0.0, 0.0, rest_z - np.percentile(T_np[..., 2].min(axis=1), 5)], dtype=np.float32)
        T_np[..., :3] += lift
        vertices = vertices @ R.T + lift
    joints = T_np[..., :3].copy()

    human_height = _compute_tpose_height(spec, state.betas[0], device)
    return SmplxMotion(
        raw=raw,
        spec=spec,
        state=state,
        vertices=vertices,
        joints=joints,
        T_world_joint_xyz_wxyz=T_np,
        human_height=human_height,
        device=device,
    )


def get_smplx_motion(
    motion: SmplxMotion,
    human_joint_names: Sequence[str],
    tgt_fps: int = 30,
) -> Tuple[np.ndarray, float]:
    """Return contiguous `[T, J, 7]` transforms in `human_joint_names` order."""
    src_fps = motion.mocap_frame_rate

    T_np = motion.T_world_joint_xyz_wxyz
    if tgt_fps < src_fps and src_fps % tgt_fps == 0:
        step = int(src_fps // tgt_fps)
        T_np = T_np[::step]
        aligned_fps = float(tgt_fps)
    else:
        aligned_fps = float(src_fps)

    joint_indices = [motion.spec.joint_names.index(name) for name in human_joint_names]
    return np.ascontiguousarray(T_np[:, joint_indices], dtype=np.float32), aligned_fps


def fetch_smplx_clip(
    motion_path: str,
    human_joint_names: Sequence[str],
    tgt_fps: int = 30,
    device: Optional[str] = None,
) -> Tuple[SmplxMotion, np.ndarray, float]:
    """Fetch and return the rich SMPL-X payload plus ordered transforms and FPS."""
    from pathlib import Path

    from robokit.assets import fetch

    parts = Path(motion_path).parts
    if len(parts) < 3 or parts[0] != "datasets":
        raise ValueError("Expected datasets/<name>/<clip> for an HF motion path")
    dataset = parts[1]
    body_models = str(get_body_models_dir())
    motion = load_smplx_file(str(fetch([f"datasets/{dataset}/**"]) / motion_path), body_models, device=device)
    T_world_human, fps = get_smplx_motion(motion, human_joint_names, tgt_fps=tgt_fps)
    return motion, T_world_human, fps
