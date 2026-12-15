"""Compose the RoboKit G1 with three-finger hands."""

from typing import List, Tuple

import mujoco  # pyright: ignore[reportMissingImports]


def attach_g1_dex3(scene: mujoco.MjSpec, T_world_pelvis: Tuple[float, ...]) -> List[str]:
    """Attach the fixed-base robot and return the position actuator order."""
    from robokit.assets.robots.humanoids import unitree_g1

    path = unitree_g1.URDF_WITHOUT_HAND_PATH
    robot = mujoco.MjSpec.from_file(str(path))
    for mesh in robot.meshes:
        mesh.file = str(path.parent / mesh.file)
    robot.meshdir = ""
    scene.worldbody.add_frame(pos=T_world_pelvis[:3], quat=T_world_pelvis[3:]).attach_body(
        robot.worldbody.first_body(), "robot/", ""
    )
    for body in scene.bodies:
        if body.name.startswith("robot/"):
            body.gravcomp = 1.0
    fingers = []
    for side, sign in (("left", 1), ("right", -1)):
        wrist = scene.body(f"robot/{side}_wrist_yaw_link")
        palm = wrist.add_body(name=f"robot/{side}_palm", pos=(0.037, 0, 0), gravcomp=1.0)
        palm.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0.022, 0, 0), size=(0.035, 0.036, 0.012),
                      mass=0.15, rgba=(0.29, 0.35, 0.41, 1))  # fmt: skip
        for digit, mount, lengths in (
            ("thumb", (0.013, sign * 0.038, 0.012), (0.026, 0.025, 0.021)),
            ("middle", (0.052, -sign * 0.016, 0.007), (0.036, 0.028)),
            ("index", (0.051, sign * 0.017, 0.006), (0.033, 0.026)),
        ):
            link = palm
            for i, length in enumerate(lengths):
                name = f"robot/{side}_hand_{digit}_{i}"
                pos = mount if i == 0 else (lengths[i - 1], 0, 0)
                link = link.add_body(name=name, pos=pos, gravcomp=1.0)
                thumb_swivel = digit == "thumb" and i == 0
                axis = (0, 0, sign) if thumb_swivel else (0, -sign, 0)
                low, high = (-0.8, 0.8) if thumb_swivel else (-1.45, 1.45)
                joint = link.add_joint(name=f"{name}_joint", axis=axis, range=(low, high), armature=0.001)
                fingers.append(joint.name)
                link.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, length, 0, 0),
                              size=(0.009, 0, 0), mass=0.018, friction=(1.2, 0.01, 0.0001),
                              rgba=(0.16, 0.2, 0.23, 1))  # fmt: skip

    order = [
        f"robot/{side}_{joint}_joint"
        for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        for side in ("left", "right")
    ]
    order += [f"robot/waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    order += [
        f"robot/{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ]
    order += fingers
    return order
