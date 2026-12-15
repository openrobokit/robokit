# /// script
# requires-python = ">=3.9"
# dependencies = ["robokit[mj]", "huggingface-hub"]
#
# [tool.uv.sources]
# robokit = { path = "../..", editable = true }
# ///
"""Rebuild `tests/fixtures/hub`, mesh-free copies of the asset files robokit reads, from a text-only snapshot.

Usage:
    uv run tests/fixtures/make_hub.py
"""

import fnmatch
import importlib
import os
import pkgutil
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
import trimesh
from huggingface_hub import HfApi, snapshot_download

from robokit import assets
from robokit.xform.numpy import euler_angles_to_matrix


LOCAL = assets.ASSETS_DIR / assets.REVISION  # full local assets, possibly partial; meshes come from here
HUB = Path(__file__).resolve().parent / "hub" / assets.HF_REPO_ID
EXTRA = ["datasets/nist_assembly/**"]  # read by tasks beyond module constants
TEXT = (".urdf", ".xml", ".yaml", ".yml", ".json", ".txt", ".npz", ".assembly-nist")


def module_patterns() -> list:
    """Every pattern the asset modules fetch."""
    patterns, real, empty = list(EXTRA), assets.fetch, Path(tempfile.mkdtemp())
    assets.fetch = lambda patterns_=None, revision=None, repo_id=assets.HF_REPO_ID, home=None: (
        patterns.extend(patterns_ or []) or empty
    )
    for package in ("robokit.assets.robots", "robokit.assets.datasets"):
        for info in pkgutil.walk_packages(importlib.import_module(package).__path__, package + "."):
            importlib.import_module(info.name)
    assets.fetch = real
    return sorted(set(patterns))


def referenced(source: Path) -> set:
    """Reimport the asset modules with `fetch` pointed at `source`; return the files their Path constants name."""
    real, assets.fetch = assets.fetch, lambda patterns=None, revision=None, repo_id=assets.HF_REPO_ID, home=None: source
    files = {p.relative_to(source).as_posix() for e in EXTRA for p in (source / e[:-3]).rglob("*") if p.is_file()}
    for package in ("robokit.assets.robots", "robokit.assets.datasets"):
        for info in pkgutil.walk_packages(importlib.import_module(package).__path__, package + "."):
            module = importlib.reload(importlib.import_module(info.name))
            values = list(vars(module).values())
            while values:
                value = values.pop()
                if isinstance(value, dict):
                    values += value.values()
                elif isinstance(value, (list, tuple)):
                    values += value
                elif isinstance(value, Path) and source in Path(os.path.normpath(value)).parents:
                    path = Path(os.path.normpath(value))  # not resolved: snapshot files link to blobs
                    robot_dir = path.is_dir() and path.relative_to(source).parts[0] == "robots"  # datasets stay out
                    found = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file() and robot_dir]
                    files |= {p.relative_to(source).as_posix() for p in found}
    assets.fetch = real
    return files


def local_mesh(source: Path, path: Path, local_root: Path = LOCAL) -> Optional[Path]:
    """The local copy of a mesh next to `path` in the snapshot `source`, if fetched."""
    if source not in path.parents:
        return None
    local = local_root / path.relative_to(source)
    return local if local.is_file() else None


def strip_urdf(source: Path, path: Path, target: Path, local: Path = LOCAL):
    """Drop visuals; replace each collision mesh by its bounding box, or drop it when no local mesh exists."""
    tree = ET.parse(path)
    for link in tree.getroot().iter("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                continue
            name = mesh.get("filename", "").replace("package://", "")
            candidates = [path.parent / name] + [p / name.split("/", 1)[-1] for p in [path.parent, *path.parents]]
            found = [local_mesh(source, Path(os.path.normpath(p)), local) for p in candidates]
            mesh_path = next((p for p in found if p is not None), None)
            if mesh_path is None:
                link.remove(collision)
                continue
            scale = np.array([float(s) for s in mesh.get("scale", "1 1 1").split()])
            lo, hi = trimesh.load(mesh_path, force="mesh", process=False).bounds * scale
            origin = collision.find("origin")
            if origin is None:
                origin = ET.SubElement(collision, "origin")
            xyz = np.array([float(v) for v in origin.get("xyz", "0 0 0").split()])
            rpy = np.array([float(v) for v in origin.get("rpy", "0 0 0").split()])
            center = xyz + euler_angles_to_matrix(rpy[::-1], "ZYX") @ ((lo + hi) / 2)
            origin.set("xyz", " ".join(f"{v:.6g}" for v in center))
            geometry = collision.find("geometry")
            geometry.remove(mesh)
            ET.SubElement(geometry, "box", size=" ".join(f"{max(v, 1e-4):.6g}" for v in hi - lo))
    target.write_bytes(ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True))


def strip_mjcf(source: Path, path: Path, target: Path, local: Path = LOCAL):
    """Swap each mesh geom for its compiled bounding box (a 1 cm box without local meshes); drop meshes and textures."""
    spec = mujoco.MjSpec.from_file(str(path))
    for texture in list(spec.textures):
        spec.delete(texture)
    for material in spec.materials:
        material.textures = [""] * len(material.textures)
    local_dir = local / path.parent.relative_to(source)
    spec.meshdir = str(local_dir / spec.meshdir) if spec.meshdir else str(local_dir)
    try:
        model = spec.compile()
    except ValueError:
        model = None
    for geom in spec.geoms:
        if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
            geom.type, geom.meshname = mujoco.mjtGeom.mjGEOM_BOX, ""
            if model is None:
                geom.size = [0.01, 0.01, 0.01]
                continue
            box, rot = model.geom_aabb[geom.id], np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[geom.id])
            geom.size = np.maximum(box[3:], 1e-4)
            geom.pos, geom.quat = model.geom_pos[geom.id] + rot.reshape(3, 3) @ box[:3], model.geom_quat[geom.id]
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    spec.meshdir = ""
    # defaults keep their mesh and type; every geom now names its own, so drop them
    text = re.sub(r'(<geom\b[^>]*?) mesh="[^"]*"', r"\1", spec.to_xml())
    text = re.sub(r'(<geom\b[^>]*?) type="mesh"', r"\1", text)
    mujoco.MjModel.from_xml_string(text)  # the stripped model must still compile
    target.write_text(text)


def main():
    patterns = module_patterns()
    text = [f"{p[:-3]}/*{ext}" if p.endswith("/**") else p for p in patterns for ext in TEXT]
    listed = HfApi().list_repo_files(assets.HF_REPO_ID, repo_type="dataset", revision=assets.REVISION)
    match = re.compile("|".join(fnmatch.translate(p) for p in text)).match  # one regex: 9500 files by 2000 patterns
    wanted = [f for f in listed if match(f)]
    cache = Path(tempfile.gettempdir()) / "robokit_hub_source"
    source = Path(
        snapshot_download(
            assets.HF_REPO_ID, repo_type="dataset", revision=assets.REVISION, allow_patterns=wanted, cache_dir=cache
        )
    ).resolve()
    shutil.rmtree(HUB, ignore_errors=True)
    for relative in sorted(referenced(source)):
        path, target = source / relative, HUB / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".urdf":
            strip_urdf(source, path, target)
        elif path.suffix == ".xml" and "<mujoco" in path.read_text(errors="ignore"):
            try:
                strip_mjcf(source, path, target)
            except ValueError as error:  # a part MuJoCo can't load alone, as an older schema: copied verbatim
                print(f"copied {relative}: {str(error).splitlines()[0]}")
                shutil.copyfile(path, target)
        elif path.suffix == ".npz":
            with np.load(path) as data:  # the first 8 rows, enough for a test's few worlds
                np.savez_compressed(target, **{k: v[:8] if v.ndim else v for k, v in data.items()})
        elif path.suffix in TEXT:
            shutil.copyfile(path, target)
    rotate_fixtures()
    hammer_fixtures()
    supermimic_reorient_fixtures()
    github_fixtures()
    files = [p for p in HUB.parent.parent.rglob("*") if p.is_file()]
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.2f} MB in {HUB.parent.parent}")


def rotate_fixtures():
    """The rotate task's Sharpa assets, scenes and grasp caches, from the copy `Spec.fetch` made."""
    from robokit.tasks.dex import rotate

    local = rotate.SPEC.fetch("robots/sharpa_wave/scene.xml").parents[2]
    target = HUB.parent.parent / "sharpa_rl_unilab"
    shutil.rmtree(target, ignore_errors=True)
    for name in ("scene.xml", "right_sharpa_wave.xml"):
        (target / "robots/sharpa_wave").mkdir(parents=True, exist_ok=True)
        try:
            strip_mjcf(local, local / "robots/sharpa_wave" / name, target / "robots/sharpa_wave" / name, local)
        except ValueError:  # the hand alone, a part of the scene
            shutil.copyfile(local / "robots/sharpa_wave" / name, target / "robots/sharpa_wave" / name)
    (target / "caches").mkdir()
    for cache in sorted((local / "caches").glob("*.npy")):
        np.save(target / "caches" / cache.name, np.load(cache)[:16])  # 16 grasps a scale, for a test's few worlds


def box_mesh(mesh: Path, target: Path):
    """Write the bounding box of `mesh` to `target`, in `target`'s format: a 12-triangle stand-in."""
    lo, hi = trimesh.load(mesh, force="mesh", process=False).bounds
    target.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(np.maximum(hi - lo, 1e-4)).apply_translation((lo + hi) / 2).export(target)


def hammer_fixtures():
    """The hammer task's dataset files: the arm's URDF with boxes, the hammer's URDFs with box meshes, the swing."""
    hub = {  # where the hammer task's robot, hammer and swing are in robokit's assets
        "robot": "robots/robot_description/assembly/iiwa14_sharpa",
        "tool": "datasets/dextoolbench/objects/hammer/claw_hammer",
        "traj": "datasets/dextoolbench/trajectories/hammer/claw_hammer/swing_down.json",
    }
    local = assets.fetch([f"{hub['robot']}/**", f"{hub['tool']}/**", hub["traj"]])
    robot = Path(hub["robot"]) / "iiwa14_left_sharpa_adjusted_restricted.urdf"
    (HUB / robot).parent.mkdir(parents=True, exist_ok=True)
    strip_urdf(local, local / robot, HUB / robot, local)
    (HUB / hub["tool"]).mkdir(parents=True, exist_ok=True)
    for urdf in (local / hub["tool"]).glob("*.urdf"):
        shutil.copyfile(urdf, HUB / hub["tool"] / urdf.name)
        for mesh in ET.parse(urdf).getroot().iter("mesh"):
            box_mesh(local / hub["tool"] / mesh.get("filename"), HUB / hub["tool"] / mesh.get("filename"))
    (HUB / hub["traj"]).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local / hub["traj"], HUB / hub["traj"])


def github_fixtures():
    """The GitHub-only humanoids' URDFs (`ASSETS_DIR/github`), boxes for their meshes."""
    from robokit.assets.robots.humanoids import hightorque_hi

    root = hightorque_hi._DIR
    target = HUB.parent.parent / "github" / hightorque_hi.REPO / hightorque_hi.REVISION
    shutil.rmtree(target, ignore_errors=True)
    (target / hightorque_hi.URDF_PATH.relative_to(root)).parent.mkdir(parents=True)
    strip_urdf(root, hightorque_hi.URDF_PATH, target / hightorque_hi.URDF_PATH.relative_to(root), root)


def supermimic_reorient_fixtures():
    """Wuji Hand 1's GitHub files under `~/.robokit`: its MJCF and box stand-ins for its meshes."""
    from robokit.tasks.dex import supermimic_reorient as task

    sha = task.WUJI.split("/")[-2]
    local = Path.home() / ".robokit" / "assets" / "wuji-description" / sha
    target = HUB.parent.parent / "wuji-description" / sha
    shutil.rmtree(target, ignore_errors=True)
    xml = Path(task.SPEC.hand_xml)
    (target / xml).parent.mkdir(parents=True)
    shutil.copyfile(local / xml, target / xml)
    for mesh in ET.parse(local / xml).getroot().iter("mesh"):
        relative = xml.parent.parent / mesh.get("file").removeprefix("../")
        if (local / relative).is_file():
            box_mesh(local / relative, target / relative)


if __name__ == "__main__":
    main()
