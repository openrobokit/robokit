"""A 77-vertex SMPL-X stand-in: one rigid vertex per joint, landmark and crown, so posed bodies have closed forms."""

from typing import Dict, List, Tuple

import numpy as np

from robokit.smplx import SMPLX_JOINT_NAMES, SMPLX_STATIC_LANDMARK_NAMES, BodyModelSpec


def stub_layout() -> Tuple[Dict[str, np.ndarray], Dict[str, Tuple[str, np.ndarray]]]:
    """Return native Y-up rest positions per joint and `{landmark: (joint, position)}`; +x is the body's left."""
    joints = {
        "pelvis": (0.0, 0.95, 0.0),
        "spine1": (0.0, 1.05, 0.0),
        "spine2": (0.0, 1.18, 0.0),
        "spine3": (0.0, 1.25, 0.0),
        "neck": (0.0, 1.5, 0.0),
        "head": (0.0, 1.62, 0.0),
        "jaw": (0.0, 1.58, 0.05),
        "left_eye_smplhf": (0.03, 1.66, 0.08),
        "right_eye_smplhf": (-0.03, 1.66, 0.08),
    }
    landmarks = {"nose": ("head", (0.0, 1.62, 0.1))}
    for side, s in (("left", 1.0), ("right", -1.0)):
        joints.update(
            {
                f"{side}_hip": (0.09 * s, 0.87, 0.0),
                f"{side}_knee": (0.1 * s, 0.5, 0.0),
                f"{side}_ankle": (0.1 * s, 0.1, 0.0),
                f"{side}_foot": (0.1 * s, 0.03, 0.12),
                f"{side}_collar": (0.07 * s, 1.42, 0.0),
                f"{side}_shoulder": (0.17 * s, 1.42, 0.0),
                f"{side}_elbow": (0.45 * s, 1.42, 0.0),
                f"{side}_wrist": (0.7 * s, 1.42, 0.0),
            }
        )
        for finger, dz in (("index", 0.03), ("middle", 0.01), ("ring", -0.01), ("pinky", -0.03)):
            for k in (1, 2, 3):
                joints[f"{side}_{finger}{k}"] = ((0.7 + 0.08 + 0.025 * (k - 1)) * s, 1.42, dz)
            landmarks[f"{side}_{finger}"] = (f"{side}_{finger}3", ((0.7 + 0.15) * s, 1.42, dz))
        for k in (1, 2, 3):
            joints[f"{side}_thumb{k}"] = ((0.7 + 0.03) * s, 1.42, 0.03 + 0.025 * k)
        landmarks[f"{side}_thumb"] = (f"{side}_thumb3", ((0.7 + 0.03) * s, 1.42, 0.125))
        landmarks[f"{side}_eye"] = ("head", (0.03 * s, 1.66, 0.09))
        landmarks[f"{side}_ear"] = ("head", (0.07 * s, 1.62, 0.0))
        landmarks[f"{side}_big_toe"] = (f"{side}_foot", (0.1 * s, 0.0, 0.2))
        landmarks[f"{side}_small_toe"] = (f"{side}_foot", (0.14 * s, 0.0, 0.18))
        landmarks[f"{side}_heel"] = (f"{side}_foot", (0.1 * s, 0.0, -0.05))
    rest = {name: np.asarray(joints[name], dtype=np.float32) for name in SMPLX_JOINT_NAMES}
    return rest, {name: (landmarks[name][0], np.asarray(landmarks[name][1], np.float32)) for name in landmarks}


def build_smplx_spec(gender: str = "neutral", num_betas: int = 10) -> BodyModelSpec:
    """Build the stand-in spec; beta 0 scales the body by `1 + 0.05 * beta_0` about the floor origin."""
    rest, landmarks = stub_layout()
    names = list(SMPLX_JOINT_NAMES)
    parents = {"pelvis": "", "left_hip": "pelvis", "right_hip": "pelvis", "spine1": "pelvis", "spine2": "spine1"}
    parents.update({"spine3": "spine2", "neck": "spine3", "head": "neck", "jaw": "head"})
    parents.update({"left_eye_smplhf": "head", "right_eye_smplhf": "head"})
    for side in ("left", "right"):
        chain = ["hip", "knee", "ankle", "foot"]
        parents.update({f"{side}_{a}": f"{side}_{b}" for a, b in zip(chain[1:], chain)})
        parents.update({f"{side}_collar": "spine3", f"{side}_shoulder": f"{side}_collar"})
        parents.update({f"{side}_elbow": f"{side}_shoulder", f"{side}_wrist": f"{side}_elbow"})
        for finger in ("index", "middle", "ring", "pinky", "thumb"):
            parents.update({f"{side}_{finger}1": f"{side}_wrist", f"{side}_{finger}2": f"{side}_{finger}1"})
            parents[f"{side}_{finger}3"] = f"{side}_{finger}2"
    owners: List[str] = [*names, *(landmarks[n][0] for n in SMPLX_STATIC_LANDMARK_NAMES), "head"]
    v_template = np.stack(
        [*(rest[n] for n in names), *(landmarks[n][1] for n in SMPLX_STATIC_LANDMARK_NAMES), (0.0, 1.75, 0.0)]
    ).astype(np.float32)
    num_vertices, num_joints = len(v_template), len(names)
    shapedirs = np.zeros((num_vertices, 3, num_betas), dtype=np.float32)
    shapedirs[:, :, 0] = 0.05 * v_template
    J_regressor = np.zeros((num_joints, num_vertices), dtype=np.float32)
    J_regressor[:, :num_joints] = np.eye(num_joints)
    lbs_weights = np.zeros((num_vertices, num_joints), dtype=np.float32)
    lbs_weights[np.arange(num_vertices), [names.index(o) for o in owners]] = 1.0
    return BodyModelSpec(
        name=f"smplx_{gender}",
        v_template=v_template,
        shapedirs=shapedirs,
        posedirs=np.zeros(((num_joints - 1) * 9, num_vertices * 3), dtype=np.float32),
        J_regressor=J_regressor,
        parents=np.array([names.index(parents[n]) if parents[n] else -1 for n in names], dtype=np.int64),
        lbs_weights=lbs_weights,
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
        joint_names=names,
        num_betas=num_betas,
        static_landmark_names=list(SMPLX_STATIC_LANDMARK_NAMES),
        static_landmark_vertex_ids=np.arange(num_joints, num_joints + len(SMPLX_STATIC_LANDMARK_NAMES)),
        metadata={"gender": gender, "hands_meanl": np.zeros(45, np.float32), "hands_meanr": np.zeros(45, np.float32)},
    )
