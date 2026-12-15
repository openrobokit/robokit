# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""Retarget a dataset's interactions (default: ParaHome) with 08's held-grasp pipeline in batches of 32."""

import argparse
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import viser
import warp as wp

from robokit.assets import REVISION, RUNS_DIR
from robokit.helpers.full_body_retargeting import (
    DATASETS,
    FullBodyRetargeter,
    Interval,
    find_intervals,
    load_clip,
    object_mesh,
    sequences,
    solve_grasp_refine_batch,
)
from robokit.robo import Robot
from robokit.utils.visualize_utils import ViserBatchUrdf


def _view_results(output_dir: Path, dataset: str, robot: Optional[Robot] = None) -> None:
    files = {str(path.relative_to(output_dir)): path for path in sorted(output_dir.glob("*/*.npz"))}
    if not files:
        print("No saved clips to visualize.")
        return
    if robot is None:
        from robokit.assets.robots.assembly import g1_inspire

        robot = Robot.load(
            str(g1_inspire.URDF_PATH),
            load_meshes=True,
            load_collision_spheres=True,
            collision_spheres_path=g1_inspire.COLLISION_SPHERE_PATH,
        )
    num_dofs = robot.num_actuated_joints

    # --- viewer: robot, objects, contact targets (green) and pads (purple) while in contact; clips load when picked ---
    server = viser.ViserServer()
    server.scene.set_up_direction("+z")
    server.scene.add_grid("/ground", width=6, height=6)
    robot_viz = ViserBatchUrdf(server, robot, batch_size=1, root_node_name="/robot")
    selection = server.gui.add_dropdown("Clip", options=tuple(files))
    playing = server.gui.add_checkbox("Play", True)
    frame_slider = server.gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    current, handles, start = "", [], np.zeros(3)

    @server.on_client_connect
    def center(client: viser.ClientHandle) -> None:
        client.camera.position = start + np.array([2.0, -3.0, 2.0])  # (look_at last: moving the camera moves it)
        client.camera.look_at = start + np.array([0.0, 0.0, 0.5])

    while True:
        if selection.value != current:
            current = selection.value
            with np.load(files[current], allow_pickle=False) as result:
                qpos, fps, names = result["qpos"], float(result["fps"]), result["object_names"].tolist()
                sides = [side for side in ("right", "left") if f"{side}_contact_mask" in result.files]
                points = [
                    np.concatenate([result[f"{side}_{kind}"] for side in sides], axis=1)
                    for kind in ("targets_world", "contacts_world")
                ]
                mask = np.concatenate([result[f"{side}_contact_mask"] for side in sides], axis=1)
            T_world_object = qpos[:, 7 + num_dofs :].reshape(len(qpos), -1, 7)
            with server.atomic():
                for handle in handles:
                    handle.remove()
                meshes = [object_mesh(dataset, name) for name in names]
                objects = [
                    server.scene.add_mesh_simple(f"/objects/{i}", mesh.vertices, mesh.faces, color=(230, 130, 40))
                    for i, mesh in enumerate(meshes)
                ]
                spheres = [
                    [server.scene.add_icosphere(f"/contacts/{kind}_{i}", radius=r, color=c) for i in range(p.shape[1])]
                    for kind, r, c, p in (
                        ("target", 0.004, (40, 220, 80), points[0]),
                        ("pad", 0.0028, (190, 50, 230), points[1]),
                    )
                ]
                handles = objects + spheres[0] + spheres[1]
                frame_slider.value, frame_slider.max = 0, max(len(qpos) - 1, 1)
            start = qpos[0, :3].astype(np.float64)
            for client in server.get_clients().values():
                center(client)
        f = min(int(frame_slider.value), len(qpos) - 1)
        with server.atomic(), wp.ScopedDevice("cpu"):
            robot_viz.update_cfg(qpos[f : f + 1, 7 : 7 + num_dofs], qpos[f : f + 1, :7])
            for i, handle in enumerate(objects):
                handle.position, handle.wxyz = T_world_object[f, i, :3], T_world_object[f, i, 3:]
            for spheres_of, track in zip(spheres, points):
                for i, handle in enumerate(spheres_of):
                    handle.position, handle.visible = track[f, i], bool(mask[f, i])
        time.sleep(1.0 / fps)
        if playing.value:
            frame_slider.value = (f + 1) % len(qpos)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="parahome", choices=DATASETS, help="dataset (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, help="NPZ output directory (default: RUNS_DIR/full_body/<dataset>)")
    parser.add_argument("--batch-size", type=int, default=32, help="clips per solve (default: 32)")
    parser.add_argument("--limit", type=int, help="first N indexed clips (default: two batches); zero processes all")
    viewer = parser.add_mutually_exclusive_group()
    viewer.add_argument("--no-viz", action="store_true", help="save results and exit without playback")
    viewer.add_argument("--viz-only", action="store_true", help="browse saved results without solving")
    args = parser.parse_args()
    if args.limit is None:
        args.limit = 2 * args.batch_size
    if args.batch_size < 1 or args.limit < 0:
        parser.error("--batch-size must be positive and --limit must be nonnegative")
    args.output_dir = args.output_dir or RUNS_DIR / "full_body" / args.dataset
    if args.viz_only:
        _view_results(args.output_dir, args.dataset)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    start = time.perf_counter()

    # --- dataset: index its interactions once ---
    manifest = args.output_dir / "intervals.json"
    if manifest.exists():
        index = json.loads(manifest.read_text())
        if index["asset_revision"] != REVISION:
            parser.error("output directory contains a different asset revision")
        intervals = [Interval(**row) for row in index["intervals"]]
    else:
        names = sequences(args.dataset)
        intervals = []
        for i, sequence in enumerate(names):
            intervals.extend(find_intervals(args.dataset, sequence, device))
            print(f"indexed {i + 1}/{len(names)} sequences: {len(intervals)} interactions", flush=True)
            if 0 < args.limit <= len(intervals):
                break  # enough for `--limit`; only a whole index is saved
        else:
            temporary = manifest.with_suffix(".tmp")
            temporary.write_text(json.dumps({"asset_revision": REVISION, "intervals": [asdict(r) for r in intervals]}))
            temporary.replace(manifest)
    if args.limit:
        intervals = intervals[: args.limit]
    pending = [
        row for row in intervals if not (args.output_dir / row.sequence / f"{row.start:06d}_{row.end:06d}.npz").exists()
    ]
    natural = [[int(x) if x.isdigit() else x for x in re.split(r"(\d+)", row.sequence)] for row in pending]  # s2, s10
    order = sorted(range(len(pending)), key=lambda i: (pending[i].end - pending[i].start, natural[i], pending[i].start))
    pending = [pending[i] for i in order]
    print(f"{len(intervals)} interactions, {len(pending)} pending, batch size {args.batch_size}", flush=True)
    if not pending:
        if not args.no_viz:
            _view_results(args.output_dir, args.dataset)
        return

    # --- batches: helpers pad to the longest clip, mask temporal terms, and swap object scenes ---
    retargeter = FullBodyRetargeter(device=device, load_meshes=True)
    frames_solved = 0
    for offset in range(0, len(pending), args.batch_size):
        batch_start = time.perf_counter()
        rows = pending[offset : offset + args.batch_size]
        clips = [load_clip(row, device=device) for row in rows]
        loaded = time.perf_counter()
        results = solve_grasp_refine_batch(clips, retargeter)
        solved = time.perf_counter()

        # --- check: while a grasp is held, the hand pads reach their contact targets ---
        pads = [(r.contacts_world[s], r.targets_world[s], r.contact_masks[s]) for r in results for s in r.contact_masks]
        error = np.concatenate([np.linalg.norm(c - t, axis=-1)[m] for c, t, m in pads])
        assert error.size == 0 or error.mean() < 0.01, f"contact error {error.mean():.3g} m"

        # --- outputs: save valid frames and source metadata atomically; reruns skip completed clips ---
        for row, clip, result in zip(rows, clips, results):
            if not np.isfinite(result.qpos).all():
                raise RuntimeError(f"nonfinite result for {row.sequence} {row.start}:{row.end}")
            output = args.output_dir / row.sequence / f"{row.start:06d}_{row.end:06d}.npz"
            output.parent.mkdir(exist_ok=True)
            fields = {
                "qpos": result.qpos,
                "dataset": row.dataset,
                "frame_indices": clip.frame_indices,
                "object_names": np.asarray(clip.object_names),
                "sequence": row.sequence,
                "start": row.start,
                "end": row.end,
                "text": row.text,
                "asset_revision": REVISION,
                "fps": clip.fps,
                "human_height": clip.human_height,
                "scale": clip.scale,
            }
            for side in clip.sides:
                fields[f"{side}_targets_world"] = result.targets_world[side]
                fields[f"{side}_contacts_world"] = result.contacts_world[side]
                fields[f"{side}_contact_mask"] = result.contact_masks[side]
            temporary = output.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **fields)
            temporary.replace(output)
        frames_solved += sum(clip.num_frames for clip in clips)
        print(
            f"solved {offset + len(rows)}/{len(pending)} clips, {frames_solved} frames: "
            f"load {loaded - batch_start:.2f}s, solve {solved - loaded:.2f}s, "
            f"save {time.perf_counter() - solved:.2f}s",
            flush=True,
        )
    print(f"finished in {time.perf_counter() - start:.2f}s", flush=True)
    if not args.no_viz:
        _view_results(args.output_dir, args.dataset, retargeter.body_robot)


if __name__ == "__main__":
    main()
