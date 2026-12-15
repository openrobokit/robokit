# /// script
# requires-python = ">=3.10"
# dependencies = ["robokit[mjwarp,pt-cu126]"]
#
# [tool.uv.sources]
# robokit = { path = "../../../../..", editable = true }
# ///
"""SuperMimic: a G1 learns all 40 LAFAN1 clips (`G1_LAFAN1`) through a learned world model; or an H1 or T1 its clips.

Usage:
    uv run src/robokit/examples/rl/locomotion/07_supermimic.py  # 1 GPU, to ~/.robokit/runs/supermimic
    .venv/bin/torchrun --nproc_per_node 4 src/robokit/examples/rl/locomotion/07_supermimic.py  # 4 GPUs
    uv run src/robokit/examples/rl/locomotion/07_supermimic.py --robot h1 --motion_dir DIR  # DIR's CSVs (19 joints)
"""

import dataclasses
from typing import Literal

import tyro

from robokit.helpers.rl.supermimic import Config, train
from robokit.tasks.locomotion.g1_lafan1 import G1_LAFAN1, H1_CLIPS, T1_CLIPS


@dataclasses.dataclass
class Args(Config):
    """SuperMimic's settings and the robot."""

    robot: Literal["g1", "h1", "t1"] = "g1"  # h1, t1: their clips' --motion_dir (`g1_lafan1.build_model`)


if __name__ == "__main__":
    # every setting a flag, e.g. --iterations 3000; then scores the last checkpoint (--eval_replicas)
    args = tyro.cli(Args, use_underscores=True)
    train(args, {"g1": G1_LAFAN1, "h1": H1_CLIPS, "t1": T1_CLIPS}[args.robot])
