# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mj,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
# pyright: reportMissingImports=false
"""A MuJoCo scene as one `WarpScene`: pose a Panda to see its contacts, drag a probe to query the obstacles' SDF."""

import time

import mujoco
import numpy as np
import torch
import trimesh
import viser
import warp as wp
from robot_descriptions import panda_mj_description

from robokit.geom import WarpScene
from robokit.sim import build_sim
from robokit.utils.warp_utils import wp_vec7


# static obstacles added to the world body: (MuJoCo type, size, position)
OBSTACLES = [
    (mujoco.mjtGeom.mjGEOM_BOX, (0.15, 0.2, 0.15), (0.6, 0.0, 0.15)),
    (mujoco.mjtGeom.mjGEOM_CYLINDER, (0.05, 0.3, 0.0), (0.3, 0.4, 0.3)),
    (mujoco.mjtGeom.mjGEOM_SPHERE, (0.1, 0.0, 0.0), (0.3, -0.4, 0.5)),
    (mujoco.mjtGeom.mjGEOM_CAPSULE, (0.04, 0.2, 0.0), (-0.4, 0.0, 0.6)),
]


def geom_mesh(mjm: mujoco.MjModel, g: int) -> trimesh.Trimesh:
    """Geom `g`'s surface for display, in its frame (MuJoCo's sizes, axis along z)."""
    t, (a, b, c) = mjm.geom_type[g], mjm.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        i = mjm.geom_dataid[g]
        v, f = mjm.mesh_vertadr[i], mjm.mesh_faceadr[i]
        faces = mjm.mesh_face[f : f + mjm.mesh_facenum[i]]
        return trimesh.Trimesh(mjm.mesh_vert[v : v + mjm.mesh_vertnum[i]], faces, process=False)
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(radius=a)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(height=2 * b, radius=a)
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=a, height=2 * b)
    return trimesh.creation.box(extents=(2 * a, 2 * b, 2 * c))


def main():
    wp.init()
    device = "cuda" if wp.is_cuda_available() else "cpu"

    # --- MuJoCo model: the Panda scene plus static obstacles; one WarpScene holds every geom and colliding pair ---
    spec = mujoco.MjSpec.from_file(f"{panda_mj_description.PACKAGE_PATH}/scene.xml")
    for kind, size, pos in OBSTACLES:
        spec.worldbody.add_geom(type=kind, size=size, pos=pos)
    mjm = spec.compile()
    kin = build_sim(mjm, "mujoco", 1, cpu_state=True)  # the bodies' poses at the sliders' joints
    scene = WarpScene.from_mujoco(mjm, device)
    pairs = wp.array(scene.pairs, dtype=wp.int32, device=device)
    margin = 0.01  # pairs closer than this report their points
    print(f"{mjm.ngeom} geoms, {len(scene.pairs)} colliding pairs (robot-obstacle and self-collision)")
    # --- check: at the sliders' start (keyframe 0) every pair's distance matches MuJoCo's own ---
    kin.data.qpos.assign(mjm.key_qpos[:1])
    kin.kinematics()
    T_world_body = np.concatenate([kin.data.xpos.numpy(), kin.data.xquat.numpy()], -1).astype(np.float32)
    dist = scene.collide(wp.array(T_world_body, dtype=wp_vec7, device=device), pairs, 1.0)[0].numpy()[0]
    error = max(abs(d - kin.geom_distance(int(a), int(b), 1.0)[0]) for d, (a, b) in zip(dist, scene.pairs))
    assert error < 2e-5, f"pair distances off MuJoCo's by {error:.3g} m"

    # --- viewer: each body a frame, its collision geoms below it ---
    server = viser.ViserServer()
    server.scene.add_grid("/ground", width=2, height=2)
    shown = np.flatnonzero((mjm.geom_contype | mjm.geom_conaffinity) & (mjm.geom_type != mujoco.mjtGeom.mjGEOM_PLANE))
    bodies = [server.scene.add_frame(f"/body{b}", show_axes=False) for b in range(mjm.nbody)]
    geoms = {}
    for g in shown:
        mesh = geom_mesh(mjm, g)
        name = f"/body{mjm.geom_bodyid[g]}/geom{g}"
        geoms[g] = server.scene.add_mesh_simple(
            name, mesh.vertices, mesh.faces, position=tuple(mjm.geom_pos[g]), wxyz=tuple(mjm.geom_quat[g])
        )
    contacts = server.scene.add_line_segments("/contacts", np.zeros((1, 2, 3)), (255, 0, 0), thickness=0.004)
    sliders = []
    for j in range(mjm.njnt):
        lo, hi = mjm.jnt_range[j]
        q0 = float(mjm.key_qpos[0, mjm.jnt_qposadr[j]])
        sliders.append(server.gui.add_slider(mjm.joint(j).name, float(lo), float(hi), 0.001, q0))
    pair_gui = server.gui.add_number("Pairs in contact", 0, disabled=True)
    probe = server.scene.add_transform_controls("/probe", scale=0.15, position=(0.3, 0.0, 0.6))
    server.scene.add_icosphere("/probe/ball", radius=0.012, color=(40, 120, 255))
    link = server.scene.add_spline_catmull_rom("/probe_link", np.zeros((2, 3)), color=(40, 120, 255))
    dist_gui = server.gui.add_number("Probe SDF (m)", 0.0, disabled=True)
    snap = server.gui.add_checkbox("Snap probe to surface", False)

    while True:
        # --- geom to geom: every pair at the bodies' poses from MuJoCo's kinematics ---
        qpos = kin.data.qpos.numpy()
        qpos[0, mjm.jnt_qposadr] = [s.value for s in sliders]
        kin.data.qpos.assign(qpos)
        kin.kinematics()
        xpos, xquat = kin.data.xpos.numpy()[0], kin.data.xquat.numpy()[0]
        T_world_body = np.concatenate([xpos, xquat], -1)[None].astype(np.float32)
        dist, x1, x2, _ = scene.collide(wp.array(T_world_body, dtype=wp_vec7, device=device), pairs, margin)
        dist = dist.numpy()[0]
        near, hit = np.flatnonzero(dist < margin), np.flatnonzero(dist < 0)
        touching = set(scene.pairs[hit].ravel())  # geoms in a penetrating pair

        # --- point to geom: the static geoms' SDF at the probe, differentiable in torch ---
        point = torch.tensor(np.array([probe.position], np.float32), device=device, requires_grad=True)
        sdf, _, closest = scene.query_sdf_torch(point, torch.tensor([0, 1], device=device))
        (grad,) = torch.autograd.grad(sdf.sum(), point)
        p, d, c = point[0].detach().cpu().numpy(), float(sdf[0].detach()), closest[0].cpu().numpy()
        if snap.value:  # one Newton step along the SDF's gradient lands on the surface
            probe.position = tuple(p - d * grad[0].cpu().numpy())

        with server.atomic():
            for b, body in enumerate(bodies):
                body.position, body.wxyz = tuple(xpos[b]), tuple(xquat[b])
            for g, handle in geoms.items():
                handle.color = (230, 60, 60) if g in touching else (180, 180, 190)
            contacts.visible = len(near) > 0
            if len(near):
                contacts.points = np.stack([x1.numpy()[0, near], x2.numpy()[0, near]], 1)
            pair_gui.value = len(hit)
            dist_gui.value = round(d, 4)
            link.positions = np.stack([p, c])
        time.sleep(0.02)


if __name__ == "__main__":
    main()
