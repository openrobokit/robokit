"""User-provided MANO/SMPL-X/SMPL+H models; importing this package never downloads files."""

import os
import subprocess
from pathlib import Path
from typing import Optional, Union


def get_body_models_dir() -> Path:
    """Return the local model root, optionally overridden by `ROBOKIT_BODY_MODELS`.

    Example:
        >>> isinstance(get_body_models_dir(), Path)
        True
    """
    return Path(os.environ.get("ROBOKIT_BODY_MODELS") or Path.home() / ".robokit" / "body_models").expanduser()


def get_model_path(model: str, variant: str, path: Optional[Union[str, Path]] = None) -> Path:
    """Find a local NPZ in `path`, `ROBOKIT_BODY_MODELS` or ~/.robokit/body_models, or convert the provider's PKL once.

    Example:
        >>> # xdoctest: +REQUIRES(env:ROBOKIT_BODY_MODELS)
        >>> get_model_path("mano", "right").suffix
        '.npz'
    """
    variants = {
        "mano": ("left", "right"),
        "smplx": ("neutral", "male", "female"),
        "smplh": ("neutral", "male", "female"),
    }
    if model not in variants or variant not in variants[model]:
        raise ValueError(f"Unknown body model/variant: {model}/{variant}")
    source = (
        Path(path).expanduser()
        if path is not None
        else get_body_models_dir() / model / f"{model.upper()}_{variant.upper()}.npz"
    )
    if source.suffix not in (".npz", ".pkl"):
        raise ValueError(f"Expected an official .npz or .pkl model: {source}")
    target, pkl = source.with_suffix(".npz"), source.with_suffix(".pkl")
    if target.is_file():
        return target
    if not pkl.is_file() or model == "smplh":  # (SMPL+H ships as NPZs only)
        url = "https://smpl-x.is.tue.mpg.de/" if model == "smplx" else "https://mano.is.tue.mpg.de/"
        extract = f"Extract {pkl.name} (or {target.name}) into {target.parent}."
        if model == "smplh":
            extract = f"Extract {variant}/model.npz from its Extended SMPL+H archive (smplh.tar.xz) as {target}."
        raise FileNotFoundError(
            f"Missing {model.upper()} {variant} model: {target}\n"
            f"1. Register, accept the license, and download the model from {url}\n"
            f"2. {extract}\n"
            "3. For another location, set ROBOKIT_BODY_MODELS to the folder containing mano/, smplx/ and smplh/, "
            "or pass an explicit model path.\n"
            "Official PKLs are converted to NPZ automatically on first use. RoboKit never downloads these models."
        )
    from robokit.assets.body_models._convert import convert_model

    try:
        return convert_model(pkl, model, variant)
    except ModuleNotFoundError as error:
        if (error.name or "").split(".")[0] != "scipy":
            raise
    command = [
        "uv",
        "run",
        str(Path(__file__).with_name("_convert.py")),
        str(pkl),
        "--model",
        model,
        "--variant",
        variant,
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as error:
        raise RuntimeError(
            "PKL conversion requires uv when SciPy is absent. Install uv or supply an NPZ model."
        ) from error
    return target
