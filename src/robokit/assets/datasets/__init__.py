"""Dataset assets grouped by source: each dataset's module fetches it, and lists (`clip_names`) and loads its clips."""

import base64
import http.cookiejar
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np


FPS = 30
"""Every dataset's `load_clip` frame rate."""
HandDataset = Literal[
    "dexycb",
    "oakink2",
    "gigahands",
    "taco",
    "arctic",
    "grab",
    "hot3d",
    "h2o",
    "ho3d",
    "hoi4d",
    "parahome",
    "hocap",
    "oakink",
    "hrdexdb",
    "dexterhand",
]
BodyDataset = Literal["lafan1", "style100", "aistpp", "omomo", "amass", "bones_seed", "robomocap"]
Side = Literal["right", "left", "both"]
Hand = Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[Any, np.ndarray]]]
"""One hand on its whole clip: keypoints, wrist rotation, tracked frames, and its objects' meshes and poses."""


class RangeFile(io.RawIOBase):
    """`url` as a seekable file, read in `block`-byte HTTP ranges (through `opener`), the last two kept: remote zips."""

    def __init__(
        self, url: str, size: int, block: int = 32 << 20, opener: Optional[urllib.request.OpenerDirector] = None
    ) -> None:
        self.url, self.size, self.block, self.pos, self.blocks, self.opener = url, size, block, 0, {}, opener

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buffer: bytearray) -> int:
        view, filled = memoryview(buffer).cast("B"), 0
        while filled < len(view) and self.pos < self.size:
            block, start = divmod(self.pos, self.block)
            if block not in self.blocks:
                ranged = f"bytes={block * self.block}-{min((block + 1) * self.block, self.size) - 1}"
                request = urllib.request.Request(self.url, headers={"Range": ranged})
                with (self.opener.open if self.opener else urllib.request.urlopen)(request, timeout=300) as r:
                    self.blocks = {**dict(list(self.blocks.items())[-1:]), block: r.read()}
            data = self.blocks[block][start : start + len(view) - filled]
            view[filled : filled + len(data)] = data
            filled, self.pos = filled + len(data), self.pos + len(data)
        return filled


def unzip(archive_path: Path, folder: Path, suffix: str) -> Path:
    """Extract the archive's `suffix` files, flattened and as they are, into `folder` once; return `folder`.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     with zipfile.ZipFile(f"{tmp}/a.zip", "w") as archive:
    ...         for name in ("clips/walk.bvh", "__MACOSX/clips/._walk.bvh", "clips/README.txt"):
    ...             archive.writestr(name, "")
    ...     print([path.name for path in unzip(Path(tmp) / "a.zip", Path(tmp) / "bvh", ".bvh").iterdir()])
    ['walk.bvh']
    """
    if not folder.is_dir():
        part = folder.with_name(folder.name + ".part")  # a whole folder or none: an interrupted unzip starts over
        part.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                name = Path(member.filename).name
                if name.endswith(suffix) and not name.startswith("."):  # not macOS's `._` metadata
                    (part / name).write_bytes(archive.read(member))
        part.rename(folder)
    return folder


def mpi_download(url: str, dataset: str, path: Path) -> Path:
    """Save MPI's file at `url` to `path`, logged in with `<dataset>_USERNAME`/`_PASSWORD`; return `path`.

    >>> mpi_download(grab.MPI_URL.format("grab__s1"), "GRAB", Path("s1.zip"))  # doctest: +SKIP
    PosixPath('s1.zip')
    """
    login = {
        "username": os.environ.get(f"{dataset}_USERNAME", ""),
        "password": os.environ.get(f"{dataset}_PASSWORD", ""),
    }
    if not all(login.values()):
        site = f"https://{dataset.lower()}.is.tue.mpg.de"
        raise RuntimeError(f"{dataset}: set {dataset}_USERNAME and {dataset}_PASSWORD ({site})")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")  # a whole file or none
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
    )  # MPI's session
    request = urllib.request.Request(url, data=urllib.parse.urlencode(login).encode())
    with opener.open(request, timeout=300) as response, open(part, "wb") as file:
        if "text/html" in response.headers.get("Content-Type", ""):
            raise RuntimeError(f"{dataset} {path.name}: MPI sent a web page, not the file (wrong login?)")
        while chunk := response.read(1 << 24):
            file.write(chunk)
    part.rename(path)
    return path


def onedrive_item(share: str, path: str = "") -> dict:
    """A public OneDrive link's item (`path="/children"`: a folder's items), with the web viewer's guest token.

    >>> onedrive_item(hoi4d.SHARE)["name"]  # doctest: +SKIP
    'HOI4D_Hand_pose.zip'
    """
    guest = urllib.request.Request(
        "https://api-badgerp.svc.ms/v1.0/token",
        data=json.dumps({"appId": "5cbed6ac-a083-4e14-b191-b4ba07653de2"}).encode(),  # OneDrive's web viewer's
        headers={"Content-Type": "application/json"},
    )
    token = json.load(urllib.request.urlopen(guest, timeout=60))["token"]
    shared = "u!" + base64.urlsafe_b64encode(share.encode()).decode().rstrip("=")
    request = urllib.request.Request(
        f"https://my.microsoftpersonalcontent.com/_api/v2.0/shares/{shared}/driveitem{path}",
        headers={"Authorization": f"Badger {token}", "Prefer": "autoredeem"},
    )
    return json.load(urllib.request.urlopen(request, timeout=60))  # `@content.downloadUrl` lasts an hour


def hand_clip(
    read: Callable[[str, str, str, bool], Hand], dataset: str, clip: str, device: str, objects: bool, side: Side
) -> Tuple[Dict[str, Dict[str, np.ndarray]], List[Tuple[Any, np.ndarray]]]:
    """A hand dataset's `load_clip`: the hands `read` gives (`side`: right, left or both), their longest tracked run.

    Args:
        read: The dataset's one hand, `(clip, side, device, objects)` -> `Hand`; ValueError if the clip has none.
        dataset: Its name, for errors.
        clip: The clip.
        device: Where MANO runs.
        objects: Also the objects (the first hand read's).
        side: "right", "left", or "both" on one timeline.

    Returns:
        hands: By side, `keypoints`, world MANO-21 (T, 21, 3), and `q_wxyz_world_wrist`, the wrist's rotation (T, 4).
        objects: Each object's (or part's) mesh in metres and world pose (T, 7), NaN where untracked; `[]` without.

    >>> from robokit.assets.datasets import arctic
    >>> hands, objects = arctic.load_clip("s01/box_grab_01", objects=True, side="both")  # doctest: +SKIP
    >>> hands["left"]["keypoints"].shape[1:], hands["left"]["q_wxyz_world_wrist"].shape[1:]  # doctest: +SKIP
    ((21, 3), (4,))
    """
    loaded, tracks = {}, []  # each side's keypoints, wrist rotation and tracked frames, on the clip's whole timeline
    for name in ("right", "left") if side == "both" else (side,):
        try:
            keypoints, q_wxyz_world_wrist, valid, found = read(clip, name, device, objects and not loaded)
        except ValueError:  # the clip has no such hand
            if side != "both":
                raise
            continue
        loaded[name], tracks = (keypoints, q_wxyz_world_wrist, valid), tracks or found
    if not loaded:
        raise ValueError(f"{dataset} {clip}: no frame tracks a hand")
    if len(loaded) == 2 and not (loaded["right"][2] & loaded["left"][2]).any():  # never both: the one tracked longer
        del loaded[min(loaded, key=lambda name: loaded[name][2].sum())]
    valid = np.logical_and.reduce([hand[2] for hand in loaded.values()])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], valid.astype(int), [0]])))  # each valid run's start, end
    start, end = max(zip(edges[::2], edges[1::2]), key=lambda run: run[1] - run[0])
    hands = {
        name: {"keypoints": keypoints[start:end], "q_wxyz_world_wrist": q_wxyz_world_wrist[start:end]}
        for name, (keypoints, q_wxyz_world_wrist, _) in loaded.items()
    }
    return hands, [(mesh, T[start:end]) for mesh, T in tracks]


def mano_spec(side: str, device: str) -> Any:
    """MANO's `side` model as `robokit.smplx.BodyModelSpecTensors` on `device`, loaded once."""
    from robokit.assets.body_models import mano
    from robokit.helpers.hand_retargeting.dexycb_utils import _get_mano_spec_tensors

    return _get_mano_spec_tensors(side, mano.DIR, device)  # pyright: ignore[reportArgumentType]


def mano_hand(
    dataset: str,
    clip: str,
    side: str,
    device: str,
    pose: np.ndarray,
    betas: Any,
    transl: np.ndarray,
    valid: np.ndarray,
    tracks: List[Tuple[Any, np.ndarray]],
    spec: Any = None,
    R_world_model: Optional[np.ndarray] = None,
    t_world_model: Optional[np.ndarray] = None,
    center: bool = False,
    double: bool = False,
) -> Hand:
    """A MANO hand's `Hand`: its keypoints posed by `pose`, `betas` and `transl`, then moved into the world.

    Args:
        dataset: Its name, for errors.
        clip: Its clip, for errors.
        side: "right" or "left".
        device: Where MANO runs.
        pose: Axis-angles (T, 16, 3), the wrist's first, flat hand mean.
        betas: Shape (10,) or (T, 10).
        transl: The wrist's (`center`) or model origin's translation (T, 3).
        valid: The tracked frames (T,).
        tracks: Each object's mesh and `T_world_object` (T, 4, 4).
        spec: Its MANO model; None: `mano_spec(side, device)`.
        R_world_model: The model frame's rotation (3, 3) or (T, 3, 3); None: identity.
        t_world_model: Its translation (3,) or (T, 3); None: zero.
        center: The wrist joint at the translation (manotorch's and manopth's `center_idx=0`).
        double: Its frames twice: a midpoint between neighbors (quaternions' normalized mean), 15 to 30 fps.
    """
    from robokit.smplx import MANOPTH_KEYPOINT_PERMUTATION, BodyModelState, body_lbs_warp
    from robokit.xform.numpy import axis_angle_to_quaternion, matrix_to_quaternion, quaternion_multiply, tf_mat_to_pose7

    spec = mano_spec(side, device) if spec is None else spec
    R_world_model = np.eye(3, dtype=np.float32) if R_world_model is None else R_world_model
    t_world_model = np.zeros(3, np.float32) if t_world_model is None else t_world_model
    pose = np.ascontiguousarray(pose, dtype=np.float32)
    T = len(pose)
    state = BodyModelState(
        betas=np.ascontiguousarray(np.broadcast_to(np.asarray(betas, np.float32), (T, 10))),
        full_pose_aa=pose,
        transl=np.zeros((T, 3), np.float32),
    )
    out = body_lbs_warp(spec, state, return_landmarks=True)
    keypoints = np.concatenate([out["T_world_joint"].numpy()[..., :3], out["landmarks"].numpy()], axis=1)
    keypoints = keypoints[:, MANOPTH_KEYPOINT_PERMUTATION]
    if center:
        keypoints = keypoints - keypoints[:, :1]
    keypoints = keypoints @ np.swapaxes(R_world_model, -1, -2) + (t_world_model + transl)[:, None]
    q_wxyz_world_wrist = quaternion_multiply(matrix_to_quaternion(R_world_model), axis_angle_to_quaternion(pose[:, 0]))
    valid &= np.isfinite(keypoints).all(axis=(1, 2))
    poses = [tf_mat_to_pose7(T) for _, T in tracks]
    if double:

        def upsample(a: np.ndarray, quaternion: bool = False) -> np.ndarray:
            """Each frame, then its midpoint with the next."""
            mid = (a[:-1] + a[1:] * (np.sign((a[:-1] * a[1:]).sum(-1, keepdims=True)) if quaternion else 1)) / 2
            mid = mid / np.linalg.norm(mid, axis=-1, keepdims=True) if quaternion else mid
            return np.concatenate([np.stack([a[:-1], mid], 1).reshape(-1, *a.shape[1:]), a[-1:]])

        keypoints, q_wxyz_world_wrist = upsample(keypoints), upsample(q_wxyz_world_wrist, quaternion=True)
        poses = [np.concatenate([upsample(p[:, :3]), upsample(p[:, 3:], quaternion=True)], axis=1) for p in poses]
        valid = np.concatenate([np.stack([valid[:-1], valid[:-1] & valid[1:]], 1).ravel(), valid[-1:]])
    if not valid.any():
        raise ValueError(f"{dataset} {clip}: no frame tracks the {side} hand")
    tracks_out = [(mesh, p.astype(np.float32)) for (mesh, _), p in zip(tracks, poses)]
    return keypoints.astype(np.float32), q_wxyz_world_wrist.astype(np.float32), valid, tracks_out


def no_segments(clip: str, side: Side = "right") -> Dict[int, Tuple[int, int]]:
    """A dataset's `segments` where it has none of its own: each clip runs whole.

    >>> no_segments("any")
    {}
    """
    return {}


def no_table(clip: str) -> Optional[Dict[str, Any]]:
    """No table of its own: `hoi_tracking.build_scene` puts a floor under the objects' lowest reference states.

    >>> no_table("any")
    """
    return None


def no_articulation(clip: str, tracks: List[Tuple[Any, np.ndarray]]) -> List[Dict[str, Any]]:
    """A dataset's `articulation` where it has no articulated objects: each part free.

    >>> no_articulation("any", [])
    []
    """
    return []


def fill_tracks(tracks: List[Tuple[Any, np.ndarray]]) -> List[Tuple[Any, np.ndarray]]:
    """`load_clip`'s object tracks filled where untracked (held, or interpolated across gaps); those never tracked out.

    >>> T = np.array([[0, 0, 0, 1, 0, 0, 0], [np.nan] * 7, [2, 0, 0, -1, 0, 0, 0]])
    >>> filled = fill_tracks([(None, T), (None, np.full((3, 7), np.nan))])
    >>> len(filled), filled[0][1][1].round(3).tolist()
    (1, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    """
    filled = []
    for mesh, T in tracks:
        frames, ok = np.arange(len(T)), np.isfinite(T).all(1)
        if ok.any():  # quaternions in one hemisphere, then each channel held or interpolated
            q = T[ok, 3:]
            q = q * np.cumprod(np.r_[1.0, np.sign(np.sum(q[1:] * q[:-1], 1))])[:, None]
            T = np.stack([np.interp(frames, frames[ok], c) for c in np.c_[T[ok, :3], q].T], 1)
            filled.append((mesh, np.c_[T[:, :3], T[:, 3:] / np.linalg.norm(T[:, 3:], axis=1, keepdims=True)]))
    return filled


def gaussian(x: np.ndarray, sigma: float) -> np.ndarray:
    """`x` (frames, n) smoothed over its frames by a Gaussian `sigma` frames wide, its ends held.

    >>> gaussian(np.array([[0.0], [0.0], [3.0], [0.0], [0.0]]), 0.5).round(2).ravel().tolist()
    [0.0, 0.32, 2.36, 0.32, 0.0]
    """
    r = int(3 * sigma)
    kernel = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    padded = np.pad(x, ((r, r), (0, 0)), "edge")
    return np.stack([np.convolve(c, kernel / kernel.sum(), "valid") for c in padded.T], 1)
