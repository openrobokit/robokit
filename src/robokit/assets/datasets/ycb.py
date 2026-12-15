"""YCB Google 16k scans, by Calli et al. (CC BY 4.0), https://ycb-benchmarks.s3.amazonaws.com/index.html."""

import os
import tarfile
import tempfile
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

from filelock import FileLock

from robokit.assets import ASSETS_DIR


MODELS = (
    "002_master_chef_can", "003_cracker_box", "004_sugar_box", "005_tomato_soup_can",
    "006_mustard_bottle", "007_tuna_fish_can", "008_pudding_box", "009_gelatin_box",
    "010_potted_meat_can", "011_banana", "012_strawberry", "013_apple",
    "014_lemon", "015_peach", "016_pear", "017_orange",
    "018_plum", "019_pitcher_base", "021_bleach_cleanser", "022_windex_bottle",
    "024_bowl", "025_mug", "026_sponge", "028_skillet_lid",
    "029_plate", "030_fork", "031_spoon", "032_knife",
    "033_spatula", "035_power_drill", "036_wood_block", "037_scissors",
    "038_padlock", "040_large_marker", "042_adjustable_wrench", "043_phillips_screwdriver",
    "044_flat_screwdriver", "048_hammer", "050_medium_clamp", "051_large_clamp",
    "052_extra_large_clamp", "053_mini_soccer_ball", "054_softball", "055_baseball",
    "056_tennis_ball", "057_racquetball", "058_golf_ball", "059_chain",
    "061_foam_brick", "062_dice", "063-a_marbles", "063-b_marbles",
    "065-a_cups", "065-b_cups", "065-c_cups", "065-d_cups",
    "065-e_cups", "065-f_cups", "065-g_cups", "065-h_cups",
    "065-i_cups", "065-j_cups", "070-a_colored_wood_blocks", "070-b_colored_wood_blocks",
    "071_nine_hole_peg_test", "072-a_toy_airplane", "072-b_toy_airplane", "072-c_toy_airplane",
    "072-d_toy_airplane", "072-e_toy_airplane", "073-a_lego_duplo", "073-b_lego_duplo",
    "073-c_lego_duplo", "073-d_lego_duplo", "073-e_lego_duplo", "073-f_lego_duplo",
    "073-g_lego_duplo", "077_rubiks_cube",
)  # fmt: skip


MASS_SETTINGS = {
    "002_master_chef_can": (0.7, 1000),
    "003_cracker_box": (1.0, 50),
    "004_sugar_box": (1.0, 50),
    "007_tuna_fish_can": (0.8, 1000),
    "008_pudding_box": (0.8, 50),
    "009_gelatin_box": (1.0, 50),
    "019_pitcher_base": (1.0, 100),
    "036_wood_block": (0.8, 1000),
    "053_mini_soccer_ball": (0.5, 1000),
    "054_softball": (0.7, 1000),
    "070-a_colored_wood_blocks": (0.5, 1000),
    "071_nine_hole_peg_test": (0.5, 1000),
    "072-a_toy_airplane": (1.0, 200),
    "073-g_lego_duplo": (0.5, 1000),
}


def model_path(name: str) -> Path:
    """Cache the OBJ from an official Google scan."""
    if name not in MODELS:
        raise ValueError(f"Unknown YCB model: {name}")
    cache = Path(os.environ.get("ROBOKIT_YCB_MODELS", str(ASSETS_DIR / "ycb-google-16k")))
    target = cache / name / "textured.obj"
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(target.with_suffix(".lock")):
        if not target.is_file():
            archive = f"{name}_google_16k.tgz"
            url = f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{archive}"
            with tempfile.TemporaryDirectory(dir=target.parent) as directory:
                downloaded, staged = Path(directory) / archive, Path(directory) / target.name
                with urlopen(url, timeout=60) as response, downloaded.open("wb") as stream:
                    copyfileobj(response, stream)
                with tarfile.open(downloaded) as members:
                    member = members.extractfile(f"{name}/google_16k/{target.name}")
                    if member is None:
                        raise ValueError(f"No mesh in {archive}")
                    with member, staged.open("wb") as stream:
                        copyfileobj(member, stream)
                staged.replace(target)
    return target
