"""Replay saved SFU humanoid-retargeting results (RoboKit blue, GMR orange) over the human's joints, worst error first.

Usage:
    uv run python scripts/benchmark/humanoid_retargeting/inspect_cases.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import tyro
import viser
from viser.extras import ViserUrdf


sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from robokit.assets import RUNS_DIR
from robokit.assets.datasets import amass
from robokit.assets.robots.humanoids import unitree_g1
from robokit.helpers.humanoid_retargeting.presets.g1 import g1_smplx_online
from robokit.robo import Robot


COLORS = {"RoboKit": (0.2, 0.4, 0.9, 0.7), "GMR": (0.95, 0.55, 0.1, 0.7)}
METRICS = ("mpjpe_m", "wa_mpjpe_m", "bone_err_deg", "limit_violation_ratio", "time_ms")


def main() -> None:
    solved: dict = {}  # sequence id -> {method: saved npz}
    for path in sorted((RUNS_DIR / "benchmark/humanoid_retargeting").glob("*.npz")):
        sequence_id, method = path.name.removesuffix(".npz").split(".")
        solved.setdefault(sequence_id, {})[method] = dict(np.load(path))
    clips = {name.split("/")[-1]: name for name in amass.clip_names()}
    sequences = sorted(  # `run_benchmark.py` names each sequence after its clip
        (s for s in clips if s in solved),
        key=lambda s: -max(json.loads(str(o["metrics"]))["mpjpe_m"] for o in solved[s].values()),
    ) or sorted(clips)
    methods = sorted({m for s in solved.values() for m in s})
    names = Robot.load(str(unitree_g1.URDF_PATH)).spec.actuated_joint_names
    server = viser.ViserServer()
    bases = {m: server.scene.add_frame(f"/{m}", show_axes=False) for m in methods}
    robots = {
        m: ViserUrdf(server, Path(unitree_g1.URDF_PATH), root_node_name=f"/{m}", mesh_color_override=COLORS.get(m))
        for m in methods
    }
    order = {m: [names.index(n) for n in robot.get_actuated_joint_names()] for m, robot in robots.items()}
    sequence = server.gui.add_slider("Sequence", min=0, max=max(len(sequences) - 1, 1), step=1, initial_value=0)
    frame = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    play = server.gui.add_checkbox("Play", initial_value=bool(solved))
    info = server.gui.add_markdown("")
    human = server.scene.add_point_cloud("/human", np.zeros((1, 3)), colors=(255, 60, 60), point_size=0.04)
    data: dict = {}

    @sequence.on_update
    def load(_=None) -> None:
        sequence_id = sequences[min(sequence.value, len(sequences) - 1)]  # a slider needs two stops
        joints = amass.load_clip(clips[sequence_id], list(g1_smplx_online.skeleton.joints.values()))[0][..., :3]
        outs = solved.get(sequence_id, {})
        num_frames = min([len(joints)] + [len(s["qpos"]) for s in outs.values()])
        data["clip"] = (joints, outs, num_frames)  # one write: `show` never sees a half-swap
        frame.max = num_frames - 1
        frame.value = 0
        lines = [f"`{sequence_id}` · {len(joints)} frames at 30 fps"]
        for method, s in outs.items():
            scores = json.loads(str(s["metrics"]))
            lines.append(f"**{method}** " + " · ".join(f"{k} {scores[k]:.4g}" for k in METRICS))
        info.content = "\n\n".join(lines)
        show()

    @frame.on_update
    def show(_=None) -> None:
        joints, outs, num_frames = data["clip"]
        t = min(frame.value, num_frames - 1)  # the play loop may still hold the previous sequence's frame
        human.points = joints[t].astype(np.float32)
        for method, robot in robots.items():
            s = outs.get(method)
            robot.show_visual = s is not None
            if s is not None:
                q = s["qpos"][t]  # base xyz + wxyz, then the joints
                bases[method].position, bases[method].wxyz = q[:3], q[3:7]
                robot.update_cfg(q[7:][order[method]])

    load()
    while True:
        if play.value:
            frame.value = (frame.value + 1) % (frame.max + 1)
        time.sleep(1 / 30)


if __name__ == "__main__":
    tyro.cli(main)
