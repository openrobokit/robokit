"""Retarget every right-hand DexYCB capture in bounded geometry-aware batches."""

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
import viser
import warp as wp

from robokit.assets import RUNS_DIR
from robokit.geom import WarpScene
from robokit.helpers.hand_retargeting import HandTrajectoryRetargeter, solve_object_contact
from robokit.helpers.hand_retargeting.dexycb_utils import DexYCBVideoDataset, load_dexycb_grasp
from robokit.helpers.hand_retargeting.presets.xarm7_xhand import spec, trajectory_contact, trajectory_refine
from robokit.robo import Robot
from robokit.utils.visualize_utils import ViserBatchUrdf


T_WORLD_BASE = np.array([0.9, 0.9, 0.0, 0.70710678, 0.0, 0.0, -0.70710678], np.float32)


def _view_results(
    output_dir: Path, robot: Optional[Robot] = None, dataset: Optional[DexYCBVideoDataset] = None
) -> None:
    files = {path.stem: path for path in sorted(output_dir.glob("*.npz")) if not path.name.endswith(".tmp.npz")}
    if not files:
        print("No saved clips to visualize.")
        return
    from robokit.assets.datasets import dexycb
    from robokit.assets.robots.assembly import xarm7_xhand

    if robot is None:
        robot = Robot.load(str(xarm7_xhand.URDF_PATH), load_meshes=True)
    if dataset is None:
        dataset = DexYCBVideoDataset(dexycb.DIR, is_right=True)
    indices = {dataset[index]["capture_name"]: index for index in range(len(dataset))}
    mesh_cache: Dict[Path, trimesh.Trimesh] = {}

    num_dofs = robot.num_actuated_joints

    # --- viewer: robot, object, captured hand and contact targets (green) while in contact; clips load when picked ---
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
            data = load_dexycb_grasp(indices[current], device="cpu", dataset=dataset, mesh_cache=mesh_cache)
            with np.load(files[current], allow_pickle=False) as result:
                qpos, mask, targets = result["qpos"], result["contact_mask"], result["contact_points"]
                positions, quaternions = result["object_pos"], result["object_quat_wxyz"]
                frames = np.searchsorted(data["frame_indices"], result["frame_indices"])
                if np.any(frames >= len(data["frame_indices"])) or not np.array_equal(
                    data["frame_indices"][frames], result["frame_indices"]
                ):
                    raise ValueError(f"saved source frames do not match {current}")
            hand_vertices = data["mano_vertices"][frames]
            with server.atomic():
                for handle in handles:
                    handle.remove()
                mesh = data["object_mesh"]
                obj = server.scene.add_mesh_simple("/object", mesh.vertices, mesh.faces, color=(230, 130, 40))
                hand = server.scene.add_mesh_simple(
                    "/human", hand_vertices[0], data["mano_faces"], color=(120, 200, 130), opacity=0.35
                )
                spheres = [
                    server.scene.add_icosphere(f"/contacts/target_{i}", radius=0.004, color=(40, 220, 80))
                    for i in range(targets.shape[1])
                ]
                handles = [obj, hand, *spheres]
                frame_slider.value, frame_slider.max = 0, max(len(qpos) - 1, 1)
            start = qpos[0, :3].astype(np.float64)
            for client in server.get_clients().values():
                center(client)
        f = min(int(frame_slider.value), len(qpos) - 1)
        with server.atomic(), wp.ScopedDevice("cpu"):
            robot_viz.update_cfg(qpos[f : f + 1, 7 : 7 + num_dofs], qpos[f : f + 1, :7])
            obj.position, obj.wxyz = positions[f], quaternions[f]
            hand.vertices = hand_vertices[f]
            for i, handle in enumerate(spheres):
                handle.position, handle.visible = targets[f, i], bool(mask[f, i])
        time.sleep(1.0 / 30.0)  # (DexYCB's rate)
        if playing.value:
            frame_slider.value = (f + 1) % len(qpos)


def _solve_batch(
    captures: List[Dict[str, Any]], direct: HandTrajectoryRetargeter, refine: HandTrajectoryRetargeter
) -> Dict[str, Any]:
    lengths = np.asarray([len(data["keypoints"]) for data in captures], dtype=np.int32)
    num_frames = int(lengths.max())

    def pad(x: np.ndarray) -> np.ndarray:  # each capture's last frame held to the longest
        return np.pad(x, ((0, num_frames - len(x)),) + ((0, 0),) * (x.ndim - 1), mode="edge")

    keypoints = np.stack([pad(data["keypoints"]) for data in captures])
    T_world_object = np.stack([pad(np.c_[data["object_pos"], data["object_quat_wxyz"]]) for data in captures])
    result = solve_object_contact(direct, refine, keypoints, T_world_object, T_WORLD_BASE, lengths)
    assert result["contact_error"] < 0.05, f"contact error {result['contact_error']:.3g} m"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RUNS_DIR / "dexycb_contact",
        help="NPZ output directory (default: %(default)s)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="captures per solve")
    parser.add_argument("--limit", type=int, default=0, help="first N captures; zero processes all")
    viewer = parser.add_mutually_exclusive_group()
    viewer.add_argument("--no-viz", action="store_true", help="save results and exit without playback")
    viewer.add_argument("--viz-only", action="store_true", help="browse saved results without solving")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("--batch-size must be positive and --limit must be nonnegative")
    if args.viz_only:
        _view_results(args.output_dir)
        return

    from robokit.assets.datasets import dexycb
    from robokit.assets.robots.assembly import xarm7_xhand

    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    robot = Robot.load(
        str(xarm7_xhand.URDF_PATH),
        load_meshes=True,
        load_collision_spheres=True,
        collision_spheres_path=xarm7_xhand.COLLISION_SPHERE_PATH,
    )
    dataset = DexYCBVideoDataset(dexycb.DIR, is_right=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pending: List[Tuple[int, int]] = []
    count = min(args.limit, len(dataset)) if args.limit else len(dataset)
    for index in range(count):
        sequence = dataset[index]
        if (args.output_dir / f"{sequence['capture_name']}.npz").exists():
            continue
        num_frames = int(np.count_nonzero(np.linalg.norm(sequence["hand_pose"][:, 0, :], axis=1) > 1e-5))
        if num_frames >= 3:
            pending.append((num_frames, index))

    # --- solve: sort by length to limit padding; reuse both solvers and swap scene meshes ---
    pending.sort()
    completed = 0
    print(f"{len(pending)}/{count} right-hand captures pending")
    if not pending:
        if not args.no_viz:
            _view_results(args.output_dir, robot, dataset)
        return
    direct = HandTrajectoryRetargeter(trajectory_contact, robot, spec, device=device)
    object_meshes: Dict[Path, trimesh.Trimesh] = {}
    meshes: Dict[Path, wp.Mesh] = {}
    scene: Optional[WarpScene] = None
    refine: Optional[HandTrajectoryRetargeter] = None
    active_meshes: List[wp.Mesh] = []
    for start in range(0, len(pending), args.batch_size):
        batch_indices = [index for _, index in pending[start : start + args.batch_size]]
        captures = [
            load_dexycb_grasp(index, device=device, dataset=dataset, mesh_cache=object_meshes)
            for index in batch_indices
        ]
        captures.extend([captures[-1]] * (args.batch_size - len(captures)))
        batch_meshes = []
        for data in captures:
            path = data["object_mesh_path"]
            if path not in meshes:
                mesh = data["object_mesh"]
                meshes[path] = wp.Mesh(
                    points=wp.array(mesh.vertices.view(np.ndarray), dtype=wp.vec3, device=device),
                    indices=wp.array(mesh.faces.view(np.ndarray).ravel(), dtype=int, device=device),
                )
            batch_meshes.append(meshes[path])
        if refine is None:
            identity = wp.from_numpy(
                np.repeat(np.eye(4, dtype=np.float32)[None], args.batch_size, axis=0),
                dtype=wp.mat44,
                device=device,
            )
            offsets = np.arange(args.batch_size + 1, dtype=np.int32)
            scene = WarpScene(args.batch_size, device).add("mesh", batch_meshes, offsets, poses=identity)
            scene_indices = wp.from_numpy(np.arange(args.batch_size, dtype=np.int32), dtype=wp.int32, device=device)
            refine = HandTrajectoryRetargeter(
                trajectory_refine, robot, spec, scene=scene, device=device, scene_indices=scene_indices
            )
        else:
            assert scene is not None
            if any(current is not upcoming for current, upcoming in zip(active_meshes, batch_meshes)):
                scene.update(0, batch_meshes)
        active_meshes = batch_meshes
        began = time.perf_counter()
        result = _solve_batch(captures, direct, refine)
        for i, data in enumerate(captures[: len(batch_indices)]):
            output = args.output_dir / f"{data['capture_name']}.npz"
            temporary = output.with_suffix(".tmp.npz")
            length = len(data["keypoints"])
            np.savez_compressed(
                temporary,
                qpos=result["qpos"][i, :length],
                frame_indices=data["frame_indices"],
                contact_mask=result["contact_mask"][i, :length],
                contact_points=result["contact_points"][i, :length],
                object_pos=data["object_pos"],
                object_quat_wxyz=data["object_quat_wxyz"],
            )
            temporary.replace(output)
        completed += len(batch_indices)
        print(f"saved {completed}/{len(pending)} captures in {time.perf_counter() - began:.1f}s")
    if not args.no_viz:
        _view_results(args.output_dir, robot, dataset)


if __name__ == "__main__":
    main()
