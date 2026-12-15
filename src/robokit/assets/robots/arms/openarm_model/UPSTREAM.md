# OpenArm 1.0

The two models derive from Enactic's OpenArm MuJoCo 1.0 models at revision `d06b67e74840637e1024dbeaf84336eba79aa547`. The original model and collision geometry are copyright 2025 Enactic, Inc. under the [Apache 2.0 license](LICENSE). [Source revision](https://github.com/enactic/openarm_mujoco/tree/d06b67e74840637e1024dbeaf84336eba79aa547/v1)

The MJCF retains the source's link frames, joint limits, and inertial data. The meshes are convex hulls of the original collision meshes. RoboKit removes decorative meshes and standalone scene controls, names the TCP and trunk consistently, and supplies its own task drives and contacts. The collision hulls are also used for rendering.
