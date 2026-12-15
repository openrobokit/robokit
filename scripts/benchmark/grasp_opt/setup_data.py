"""Clone DexGraspBench and BODex at their pins into `~/.robokit/grasp_opt/` and link them DGN_2k, skipping done steps.

Usage:
    uv run scripts/benchmark/grasp_opt/setup_data.py
"""

import os
import subprocess

from robokit.assets import ROBOKIT_HOME
from robokit.assets.datasets.dexgraspnet import dgn_2k_dir


CACHE = ROBOKIT_HOME / "grasp_opt"
# (url, commit, checkout dir): DexGraspBench `baseline` is the paper's eval (30 g objects); BODex is its synthesis
DGB = (
    "https://github.com/JYChen18/DexGraspBench.git",
    "9c961a4e54f1caf7d3821ccd22d142185f083607",
    CACHE / "DexGraspBench",
)
MENAGERIE = (
    "https://github.com/google-deepmind/mujoco_menagerie.git",
    "4f896189ae5b83b76c1e43a74c02e6d673018dee",  # DexGraspBench `baseline`'s submodule pin
    DGB[2] / "third_party/mujoco_menagerie",
)
BODEX = ("https://github.com/JYChen18/BODex.git", "06b9a3c90870d33bde9d6c665d4ed2819471407e", CACHE / "BODex")


def main() -> None:
    objects = dgn_2k_dir()
    for url, commit, path in (DGB, MENAGERIE, BODEX):
        if not (path / ".git").exists():
            path.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q", str(path)], check=True)
            subprocess.run(["git", "-C", str(path), "remote", "add", "origin", url], check=True)
            if path == MENAGERIE[2]:  # only the two hands' meshes
                subprocess.run(
                    ["git", "-C", str(path), "sparse-checkout", "set", "shadow_hand", "wonik_allegro"], check=True
                )
        head = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        ).stdout.strip()
        if head != commit:
            env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}  # BODex fetches LFS files below, only the hands'
            subprocess.run(
                ["git", "-C", str(path), "fetch", "-q", "--depth", "1", "origin", commit], check=True, env=env
            )
            subprocess.run(["git", "-C", str(path), "checkout", "-q", commit], check=True, env=env)

    # both repos read objects from their own asset folder
    for link in (DGB[2] / "assets/object/DGN_2k", BODEX[2] / "src/curobo/content/assets/object/DGN_2k"):
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(objects)
    # last, so an eval-only machine without git-lfs still has everything eval.py needs
    hands = "src/curobo/content/assets/robot/allegro_description/**,src/curobo/content/assets/robot/shadow_hand/**"
    subprocess.run(["git", "-C", str(BODEX[2]), "lfs", "pull", "--include", hands], check=True)
    print(f"ready: {CACHE}")


if __name__ == "__main__":
    main()
