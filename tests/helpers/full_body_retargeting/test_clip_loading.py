"""Loading on synthetic captures: ParaHome's interval mining by hand-part proximity, other datasets' by held objects."""

from typing import Dict

import numpy as np
import pytest

from robokit.helpers.full_body_retargeting import find_intervals


pytestmark = pytest.mark.torch


class TestFindParaHomeIntervals:
    def test_mines_the_engaged_hand_and_part(self, capture: Dict):
        """Only the cup span qualifies: short spans, furniture and parts seen in under half the probes are skipped."""
        (interval,) = find_intervals("parahome", "s1")
        assert (interval.dataset, interval.sequence, interval.start, interval.end, interval.text) == (
            "parahome",
            "s1",
            0,
            40,
            "pick up cup",
        )
        assert interval.parts == {"right": "cup"}
        assert interval.sides == ["right"]
        assert interval.distances["right"] < 1e-5
        assert interval.label == "R:cup pick up cup"


class TestFindIntervals:
    def test_finds_a_carried_object_and_turns_y_up(self, monkeypatch: pytest.MonkeyPatch):
        """Not ParaHome: the right hand carries a cup 30 cm (a hold), a plate stays put; y up becomes z up."""
        import trimesh

        from robokit.helpers.full_body_retargeting import datasets, find_intervals, load_clip
        from robokit.helpers.full_body_retargeting.clip import CONTACT_MANO_INDICES, mano_index
        from robokit.smplx import BodyModelSpecTensors
        from tests.helpers.humanoid_retargeting.smplx_stub import build_smplx_spec

        monkeypatch.setattr(datasets, "_model_tensors", lambda g, b, d: BodyModelSpecTensors(build_smplx_spec(g, b), d))
        n = 60
        transl = np.zeros((n, 3), np.float32)
        transl[:, 0] = np.linspace(0.0, 0.3, n)
        objects = {"cup": np.tile(np.eye(4, dtype=np.float32), (n, 1, 1)), "plate": np.tile(np.eye(4), (n, 1, 1))}
        objects["cup"][:, :3, 3] = transl
        objects["plate"][:, :3, 3] = [3.0, 0.0, 0.0]
        capture = datasets._Capture("neutral", np.zeros((1, 10), np.float32), np.zeros((n, 55, 3), np.float32),
                                    transl, objects, [(0, n, "carry the cup")])  # fmt: skip
        rest = capture._replace(transl=np.zeros_like(transl))  # the slots at rest: the cup's surface
        joints, landmarks = datasets._skin("grab", rest, np.arange(1), "cpu")  # (z up: unturned)
        joint_indices, tip_indices = mano_index("right")
        slots = [landmarks[0, tip_indices[i]] if joint_indices[i] < 0 else joints[0, joint_indices[i], :3]
                 for i in CONTACT_MANO_INDICES]  # fmt: skip
        cup = trimesh.util.concatenate([trimesh.creation.icosphere(1, 0.01).apply_translation(p) for p in slots])
        meshes = {"cup": cup, "plate": trimesh.creation.box((0.2, 0.2, 0.02))}
        monkeypatch.setattr(datasets, "_read", lambda dataset, sequence: capture)
        monkeypatch.setattr(datasets, "object_mesh", lambda dataset, name: meshes[name])

        (interval,) = find_intervals("himo", "S01T001", "cpu")
        assert (interval.start, interval.end, interval.text, interval.parts) == (
            0,
            n,
            "carry the cup",
            {"right": "cup"},
        )
        clip = load_clip(interval, "cpu", load_scene=True)
        assert clip.object_names == ["cup"]
        assert clip.scene is not None
        assert clip.scene.names == ["plate"]
        assert clip.hands["right"].contact_mask.all(axis=0).sum() >= 2
        head, pelvis = (clip.T_native_human[0, datasets.SMPLX_JOINT_NAMES.index(j), 2] for j in ("head", "pelvis"))
        assert head > pelvis + 0.5
