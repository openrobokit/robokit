"""Dataset access paths and merged source modules, without network access."""

import fnmatch
import gzip
import importlib
import io
import json
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import trimesh

from robokit import assets


class TestDatasets:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        self.root = tmp_path
        self.fetch = Mock(return_value=tmp_path)
        monkeypatch.setattr(assets, "fetch", self.fetch)
        monkeypatch.setattr(
            "huggingface_hub.snapshot_download", Mock(side_effect=AssertionError("Unexpected HF download"))
        )
        package = importlib.import_module("robokit.assets.datasets")
        importlib.import_module("robokit.assets.retargeting").source_index.cache_clear()
        names = (
            "aistpp",
            "arctic",
            "behave",
            "chairs",
            "climb",
            "core4d",
            "couch",
            "dex_retargeting",
            "dexgraspnet",
            "dexmachina",
            "dexycb",
            "gigahands",
            "grab",
            "h2o",
            "handx",
            "himo",
            "hiphi",
            "ho3d",
            "hocap",
            "hodome",
            "hoi4d",
            "hoi_m3",
            "hograspnet",
            "hot3d",
            "hrdexdb",
            "humoto",
            "interact",
            "intercap",
            "lafan1",
            "oakink",
            "oakink2",
            "omomo",
            "parahome",
            "style100",
            "spider",
            "taco",
            "trumans",
        )
        for name in names:
            monkeypatch.delitem(sys.modules, f"robokit.assets.datasets.{name}", raising=False)
            monkeypatch.delattr(package, name, raising=False)
        yield
        for name in names:
            sys.modules.pop(f"robokit.assets.datasets.{name}", None)
            if hasattr(package, name):
                delattr(package, name)

    @pytest.mark.parametrize(
        ("module", "attribute", "args", "path", "patterns"),
        [
            (
                "dex_retargeting",
                "DEXYCB_MOTION_PATH",
                None,
                "dex_retargeting/dexycb_motion.pkl",
                ["dex_retargeting/**"],
            ),
            ("dexycb", "DIR", None, "dexycb", ["dexycb/**"]),
            ("dexmachina", "data_root", (), "dexmachina", ["dexmachina/**"]),
            ("gigahands", "data_root", (), "gigahands", ["gigahands/**"]),
            ("oakink2", "data_root", (), "oakink2", ["oakink2/**"]),
            ("parahome", "data_root", (), "parahome", ["parahome/seq/**", "parahome/smplx_seq/**"]),
            ("parahome", "mesh_dir", (), "parahome/objects", ["parahome/objects/**"]),
        ],
    )
    def test_accessors(
        self, module: str, attribute: str, args: Optional[Tuple[str, ...]], path: str, patterns: List[str]
    ):
        value = getattr(importlib.import_module(f"robokit.assets.datasets.{module}"), attribute)
        actual = value if args is None else value(*args)
        assert actual == self.root / "datasets" / path
        self.fetch.assert_called_once_with(["datasets/" + pattern for pattern in patterns])

    @pytest.mark.parametrize(
        ("module", "attribute", "archive", "member"),
        [
            ("style100", "bvh_dir", "100style/100STYLE.zip", "Aeroplane_BR.bvh"),
            ("aistpp", "motions_dir", "aistpp/motions.zip", "a.pkl"),
            ("lafan1", "bvh_dir", "lafan1/lafan1.zip", "walk1_subject1.bvh"),
        ],
    )
    def test_unzipped_releases(
        self, monkeypatch: pytest.MonkeyPatch, module: str, attribute: str, archive: str, member: str
    ):
        """The release's clips, unzipped flat once next to its zip, without macOS's `._` files or other members."""
        monkeypatch.setattr(assets, "ROBOKIT_HOME", self.root)
        index = Mock(return_value={Path(archive).name: "000.zip"})  # the zip already here: nothing to fetch
        monkeypatch.setattr(importlib.import_module("robokit.assets.retargeting"), "source_index", index)
        path = self.root / "datasets" / archive
        path.parent.mkdir(parents=True)
        with zipfile.ZipFile(path, "w") as zip_file:
            for name in (f"x/y/{member}", f"__MACOSX/x/y/._{member}", "x/Frame_Cuts.csv"):
                zip_file.writestr(name, name)
        accessor = getattr(importlib.import_module(f"robokit.assets.datasets.{module}"), attribute)
        folder = accessor()
        path.unlink()  # unzipped once: no archive needed again
        assert accessor() == folder == path.parent / folder.name
        assert [p.name for p in folder.iterdir()] == [member]

    def test_hand_releases(self, monkeypatch: pytest.MonkeyPatch):
        """ARCTIC's and GRAB's MPI zips and DexGraspNet's objects, each fetched once; ARCTIC's HF mirror first."""
        arctic = importlib.import_module("robokit.assets.datasets.arctic")
        monkeypatch.setattr(arctic, "DIR", self.root / "arctic")
        monkeypatch.delenv("ARCTIC_DIR", raising=False)
        monkeypatch.delenv("ARCTIC_USERNAME", raising=False)
        with pytest.warns(UserWarning, match="ARCTIC mirror failed"), pytest.raises(
            RuntimeError, match="ARCTIC_USERNAME"
        ):
            arctic.data_dir()  # the setup refuses the mirror
        monkeypatch.setenv("ARCTIC_USERNAME", "user")
        monkeypatch.setenv("ARCTIC_PASSWORD", "password")
        zips = {}
        for name in ("raw_seqs", "meta"):
            zips[name] = io.BytesIO()
            with zipfile.ZipFile(zips[name], "w") as zip_file:
                zip_file.writestr(f"{name}/s01/a.npy", "npy")
        opener = Mock()

        def open_zip(request, timeout):
            response = MagicMock(headers={"Content-Type": "application/octet-stream"})
            response.__enter__.return_value = response
            response.read = io.BytesIO(zips["raw_seqs" if "raw_seqs" in request.full_url else "meta"].getvalue()).read
            return response

        opener.open.side_effect = open_zip
        monkeypatch.setattr("urllib.request.build_opener", Mock(return_value=opener))
        with pytest.warns(UserWarning, match="ARCTIC mirror failed"):
            assert arctic.data_dir() == self.root / "arctic"
        assert arctic.data_dir() == self.root / "arctic"
        assert (self.root / "arctic/raw_seqs/s01/a.npy").read_text() == "npy"
        assert sorted(p.name for p in (self.root / "arctic").iterdir()) == ["meta", "raw_seqs"]
        assert opener.open.call_count == 2
        shutil.rmtree(self.root / "arctic")

        def snapshot_download(repo_id, repo_type, revision, allow_patterns, local_dir):  # the mirror: the same zips
            for pattern in allow_patterns:
                (local_dir / pattern).parent.mkdir(parents=True, exist_ok=True)
                (local_dir / pattern).write_bytes(zips[Path(pattern).stem].getvalue())
            return str(local_dir)

        monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
        assert arctic.data_dir() == self.root / "arctic"
        assert (self.root / "arctic/meta/s01/a.npy").read_text() == "npy"
        assert sorted(p.name for p in (self.root / "arctic").iterdir()) == ["meta", "raw_seqs"]
        assert opener.open.call_count == 2
        monkeypatch.setattr(
            "huggingface_hub.snapshot_download", Mock(side_effect=AssertionError("Unexpected HF download"))
        )

        grab = importlib.import_module("robokit.assets.datasets.grab")
        monkeypatch.setattr(grab, "DIR", self.root / "grab")
        monkeypatch.delenv("GRAB_DIR", raising=False)
        monkeypatch.setenv("GRAB_USERNAME", "user")
        monkeypatch.setenv("GRAB_PASSWORD", "password")
        opener.reset_mock()

        def open_grab(request, timeout):
            folder = next(f for f, name in grab.ARCHIVES.items() if request.full_url.endswith(f"={name}.zip"))
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as zip_file:
                zip_file.writestr(f"{folder}/a.npz", "npz")
            response = MagicMock(headers={"Content-Type": "application/octet-stream"})
            response.__enter__.return_value = response
            response.read = io.BytesIO(archive.getvalue()).read
            return response

        opener.open.side_effect = open_grab
        with pytest.warns(UserWarning, match="GRAB mirror failed"):  # the setup refuses the mirror: MPI
            assert grab.data_dir() == self.root / "grab"
        assert grab.data_dir() == self.root / "grab"
        assert sorted(p.name for p in (self.root / "grab").iterdir()) == sorted(grab.ARCHIVES)
        assert (self.root / "grab/s10/a.npz").read_text() == "npz"
        assert opener.open.call_count == len(grab.ARCHIVES) == 12

        dexgraspnet = importlib.import_module("robokit.assets.datasets.dexgraspnet")
        monkeypatch.setattr(dexgraspnet, "DIR", self.root / "dexgraspnet")

        def hf_hub_download(repo, path, repo_type, revision, local_dir):
            archive = Path(local_dir) / path
            archive.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive, "w:gz") as tar:
                info = tarfile.TarInfo("DGN_2k/valid_split/all.json")
                info.size = 2
                tar.addfile(info, io.BytesIO(b"{}"))
            return str(archive)

        download = Mock(side_effect=hf_hub_download)
        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
        folder = self.root / "dexgraspnet/DGN_2k"
        assert dexgraspnet.dgn_2k_dir() == dexgraspnet.dgn_2k_dir() == folder
        assert (folder / "valid_split/all.json").exists()
        assert not (self.root / "dexgraspnet/object_assets/DGN_2k_processed.tar.gz").exists()  # unpacked, then removed
        download.assert_called_once()
        self.fetch.assert_not_called()

    def test_source_releases(self, monkeypatch: pytest.MonkeyPatch):
        """Each release's files from its `source/<dataset>/` zip shards, by range or whole shard, each fetched once."""
        package = importlib.import_module("robokit.assets.retargeting")
        monkeypatch.setattr(assets, "ROBOKIT_HOME", self.root)

        def tar(name: str) -> bytes:
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w:gz") as archive:
                info = tarfile.TarInfo(name)
                info.size = 2
                archive.addfile(info, io.BytesIO(b"{}"))
            return data.getvalue()

        npy, obj_zip = io.BytesIO(), io.BytesIO()
        np.save(npy, np.eye(4)[None])
        with zipfile.ZipFile(obj_zip, "w") as zipped:
            zipped.writestr("obj/C10001.ply", "ply")
        releases = {
            "taco": {
                "Hand_Poses/(a, b, c)/0001/right_hand.pkl": b"r",
                "Hand_Poses/(a, b, c)/0001/left_hand.pkl": b"l",
                "Object_Poses/(a, b, c)/0001/tool_001.npy": npy.getvalue(),
                "object_models_released/001_cm.obj": b"v 0 0 0\nv 100 0 0\nv 0 50 0\nf 1 2 3\n",
            },
            "hot3d": {"train_aria/clip-000001/000000.hands.json": b"{}", "object_models_eval/obj_000001.glb": b"glb"},
            "hrdexdb": {
                "human/apple/0/C2R.npy": b"c",
                "human/apple/0/hand/mano_params/00000.json": b"{}",
                "object_6d_pose_v1/human/apple_0.npz": b"t",
                "assets/mesh/apple/apple.obj": b"m",
            },
            "gigahands": {
                "annotations_v2.jsonl": b'{"scene": "p001-a", "sequence": "000"}\n',
                "hand_poses/p001-a.tar.gz": tar("p001-a/params/000.json"),
                "object_meta/0_tea/tea-kettle/tea-kettle.obj": b"o",
                "object_meta/17_instruments/ukelele_scan/ukelele.obj": b"u",
                "object_meta/17_instruments/ukelele_scan/ukelele-simplified.obj": b"s",
                "object_poses/0_tea/tea_kettle/p001-a_0000/pose/optimized_pose.json": b"{}",
                "object_poses/17_instruments/ukelele_scan/p001-a_0000/pose/optimized_pose.json": b"{}",
            },
            "oakink2": {
                "program.tar": tar("program/program_info/seq_a.json"),
                "object_raw.tar": tar("object_raw/align_ds/C1/a.ply"),
                "anno_preview/seq_a.pkl": b"p",
            },
            "oakink": {  # 1,001 files in a shard: the whole shard
                **{f"general_info/a__{i:04d}__0.pkl": b"g" for i in range(1001)},
                "image/obj.zip": obj_zip.getvalue(),
            },
            "parahome": {
                "seq/s1/joint_positions.pkl": b"j",
                "seq/s1/object_transformations.pkl": b"o",
                "seq/s1/head_tips.pkl": b"h",
                "scan/drawer/simplified/base.obj": b"b",
            },
            "h2o": {"subject1/h1/0/cam4/hand_pose_mano/000000.txt": b"1", "object/book/book.obj": b"obj"},
            "hocap": {"calibration/mano/subject_1.yaml": b"betas: []", "models/G01_1/cleaned_mesh_10000.obj": b"o"},
            "hoi4d": {"handpose_right_hand/A/0.pickle": b"r", "objpose/A.json": b"{}"},
            "omomo": {
                "a.pt": b"a",
                "height_dict.pkl": b"h",
                "release/train_diffusion_manip_seq_joints24.p": b"t",
                "objects/woodchair/woodchair.obj": b"w",
            },
            "climb": {"mocap_climb_seq_0/multi_boxes.obj": b"b"},
            "core4d": {"object_models/a.obj": b"1"},
            "core4d_v2": {"20231002/003/person_1/0.npz": b"2"},
            "core4d_synthetic": {"CORE4D_Synthetic/x/human_poses.npy": b"3"},
            "dexycb": {"calibration/a.yml": b"4"},
            "handx": {"annotations/a.json": b"5"},
            "hodome": {"object/a.npz": b"6"},
            "humoto": {"humoto/a.fbx": b"7"},
            "trumans": {"Actions/a.txt": b"8", "Scene/s.npy": b"s"},
            "interact": {"InterAct/annotation/action/a.csv": b"9", "InterAct/imhd/objects/bat/bat.obj": b"o"},
        }
        repo = self.root / "repo"
        for dataset, files in releases.items():
            index: dict = {}
            for i, name in enumerate(sorted(files)):  # 1,001 files a shard
                index.setdefault(f"{i // 1001:03d}.zip", []).append(name)
            folder = repo / "source" / dataset
            folder.mkdir(parents=True)
            (folder / "index.json").write_text(json.dumps(index))
            for shard, names in index.items():
                with zipfile.ZipFile(folder / shard, "w") as zipped:
                    for name in names:
                        zipped.writestr(name, files[name])
        downloads: List[str] = []
        ranged: List[str] = []

        def hf_hub_download(repo_id, filename, repo_type, revision, cache_dir=None, local_dir=None):
            downloads.append(filename)
            return str(repo / filename)

        def open_range(path, mode, block_size):
            ranged.append(path)
            return open(repo / path.split(f"@{package.SOURCE_REVISION}/")[1], mode)

        monkeypatch.setattr("huggingface_hub.hf_hub_download", hf_hub_download)
        monkeypatch.setattr("huggingface_hub.HfFileSystem", Mock(return_value=Mock(open=open_range)))
        for name in ("H2O_DIR", "HOI4D_DIR", "HOCAP_DIR", "PARAHOME_DIR", "OAKINK_DIR"):
            monkeypatch.delenv(name, raising=False)
        (
            climb,
            core4d,
            dexycb,
            gigahands,
            h2o,
            handx,
            hocap,
            hodome,
            hoi4d,
            hot3d,
            hrdexdb,
            humoto,
            interact,
            oakink,
            oakink2,
            omomo,
            parahome,
            taco,
            trumans,
        ) = (
            importlib.import_module(f"robokit.assets.datasets.{name}")
            for name in (
                "climb",
                "core4d",
                "dexycb",
                "gigahands",
                "h2o",
                "handx",
                "hocap",
                "hodome",
                "hoi4d",
                "hot3d",
                "hrdexdb",
                "humoto",
                "interact",
                "oakink",
                "oakink2",
                "omomo",
                "parahome",
                "taco",
                "trumans",
            )
        )
        home = self.root / "datasets"

        def everything() -> list:
            return [
                taco.clip_names(),
                sorted(p.name for p in taco.clip_dir("(a, b, c)/0001").iterdir()),
                taco.object_files("(a, b, c)/0001"),
                hot3d.clip_names(),
                [p.name for p in hot3d.clip_dir("clip-000001").iterdir()],
                hot3d.object_path(1).read_bytes(),
                hrdexdb.clip_names(),
                hrdexdb.clip_files("apple/0", objects=True),
                gigahands.clip_names(),
                gigahands.session_dir("p001-a"),
                [str(p.relative_to(home / "gigahands")) for pair in gigahands.object_files("p001-a/000") for p in pair],
                oakink2.clip_names(),
                oakink2.mesh_path("C1"),
                oakink2.anno_path("seq_a").read_bytes(),
                len(list((oakink.anno_dir() / "general_info").iterdir())),
                oakink.mesh_path("C10001").read_text(),
                sorted(p.name for p in (parahome.seq_dir() / "s1").iterdir()),
                (parahome.scan_dir() / "drawer/simplified/base.obj").read_bytes(),
                (h2o.data_dir() / "object/book/book.obj").read_bytes(),
                (hoi4d.data_dir() / "handpose_right_hand/A/0.pickle").read_bytes(),
                sorted(p.name for p in hoi4d.objects_dir().iterdir()),
                sorted(p.name for p in hocap.object_dir().iterdir()),
                omomo.intermimic_names(),
                omomo.clip_path("a").read_bytes() + omomo.height_dict_path().read_bytes(),
                [p.name for p in omomo.release_dir().iterdir()],
                omomo.mesh_path("woodchair").read_bytes(),
                [p.name for p in climb.sequence_dir().iterdir()],
                (core4d.release_dir(["object_models/"]) / "object_models/a.obj").read_bytes(),
                (core4d.release_dir(split="real_v2") / "20231002/003/person_1/0.npz").read_bytes(),
                (core4d.release_dir(split="synthetic") / "CORE4D_Synthetic/x/human_poses.npy").read_bytes(),
                (dexycb.release_dir(["calibration/"]) / "calibration/a.yml").read_bytes(),
                (handx.release_dir() / "annotations/a.json").read_bytes(),
                (hodome.release_dir() / "object/a.npz").read_bytes(),
                (humoto.release_dir() / "humoto/a.fbx").read_bytes(),
                (trumans.release_dir() / "Actions/a.txt").read_bytes(),
                (interact.release_dir() / "InterAct/annotation/action/a.csv").read_bytes(),
            ]

        first = everything()
        fetched = len(downloads), len(ranged)
        assert everything() == first
        assert (len(downloads), len(ranged)) == fetched  # nothing fetched twice
        assert sorted(d for d in downloads if d.endswith("index.json")) == sorted(
            f"source/{d}/index.json" for d in releases
        )
        assert [d for d in downloads if d.endswith(".zip")] == ["source/oakink/000.zip"]  # 1,001 files: whole shard
        assert first[-14:-9] == [["a"], b"ah", ["train_diffusion_manip_seq_joints24.p"], b"w", ["multi_boxes.obj"]]
        assert first[-9:] == [b"1", b"2", b"3", b"4", b"5", b"6", b"7", b"8", b"9"]
        with pytest.raises(AssertionError, match="unknown OMOMO object"):
            omomo.mesh_path("missing")
        [(mesh, poses)] = first[2]
        np.testing.assert_allclose(trimesh.load_mesh(mesh).extents, [1.0, 0.5, 0.0])  # centimetres to metres
        np.testing.assert_allclose(np.load(poses), np.eye(4)[None])
        assert first[:2] == [["(a, b, c)/0001"], ["left_hand.pkl", "right_hand.pkl"]]
        assert first[3:7] == [["clip-000001"], ["000000.hands.json"], b"glb", ["apple/0"]]
        frames, calibration, (mesh, track) = first[7]  # HRDexDB's v1 track and mesh: no v2 track
        assert [frames[0].name, calibration.read_bytes(), mesh.read_bytes(), track.read_bytes()] == [
            "00000.json",
            b"c",
            b"m",
            b"t",
        ]
        assert first[8:10] == [["p001-a/000"], home / "gigahands/hand_poses/p001-a"]
        assert (home / "gigahands/hand_poses/p001-a/params/000.json").exists()
        assert not (home / "gigahands/hand_poses/p001-a.tar.gz").exists()  # unpacked, then removed
        assert first[10] == [
            "object_meta/0_tea/tea-kettle/tea-kettle.obj",  # its pose folder spells `-` as `_`
            "object_poses/0_tea/tea_kettle/p001-a_0000/pose/optimized_pose.json",
            "object_meta/17_instruments/ukelele_scan/ukelele-simplified.obj",  # the one its scene's table names
            "object_poses/17_instruments/ukelele_scan/p001-a_0000/pose/optimized_pose.json",
        ]
        assert first[11:-14] == [
            ["seq_a"],
            home / "oakink2/object_raw/align_ds/C1/a.ply",
            b"p",
            1001,
            "ply",
            ["joint_positions.pkl", "object_transformations.pkl"],  # not the sequence's other files
            b"b",
            b"obj",
            b"r",
            ["handpose_right_hand", "objpose"],
            ["calibration", "models"],
        ]
        monkeypatch.setenv("PARAHOME_DIR", "/data/seq")
        assert parahome.scan_dir() == Path("/data/scan")  # the release's layout

    def test_ho3d_release(self, monkeypatch: pytest.MonkeyPatch):
        """HO-3D's zip, from its mirror or else OneDrive: only its `meta` files, read by range, once."""
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as zipped:
            for name in ("train/A/meta/0000.pkl", "train/A/rgb/0000.jpg", "train/B/meta/0000.pkl"):
                zipped.writestr(name, name[-10:])
        served = data.getvalue()
        calls: List[str] = []
        urls: List[str] = []
        mirror = [False]  # whether the mirror answers

        def urlopen(request, timeout: float = 0):
            if not isinstance(request, str) and request.get_method() == "HEAD":
                if not mirror[0]:
                    raise OSError("gone")
                return io.BytesIO()
            urls.append(request if isinstance(request, str) else request.full_url)
            calls.append(request if isinstance(request, str) else request.get_header("Range") or "")
            ranged = None if isinstance(request, str) else request.get_header("Range")
            body = served
            if ranged:
                start, end = map(int, ranged[len("bytes=") :].split("-"))
                body = served[start : end + 1]
            response = io.BytesIO(body)
            response.url, response.headers = "https://1drv/ho3d", {"Content-Range": f"bytes */{len(served)}"}
            return response

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        ho3d = importlib.import_module("robokit.assets.datasets.ho3d")
        monkeypatch.setattr(ho3d, "DIR", self.root / "ho3d")
        monkeypatch.delenv("HO3D_DIR", raising=False)
        item = {"name": "HO3D_v3.zip", "@content.downloadUrl": "https://1drv/ho3d", "size": len(served)}
        monkeypatch.setattr(ho3d, "onedrive_item", lambda share, path="": {"value": [item]})
        assert ho3d.data_dir() == ho3d.data_dir() == self.root / "ho3d"
        assert sorted(str(p.relative_to(self.root / "ho3d")) for p in (self.root / "ho3d").rglob("*.*")) == [
            "train/A/meta/0000.pkl",
            "train/B/meta/0000.pkl",
        ]
        assert len(calls) == 3  # its size, its directory, then its meta files' range
        assert set(urls) == {"https://1drv/ho3d"}  # the mirror gone: OneDrive
        shutil.rmtree(self.root / "ho3d")
        mirror[0], urls[:] = True, []
        monkeypatch.setattr(ho3d, "MIRROR_SIZE", len(served))
        assert ho3d.data_dir() == self.root / "ho3d"
        assert set(urls) == {ho3d.MIRROR}

    def test_official_sources(self, monkeypatch: pytest.MonkeyPatch):
        """BEHAVE, COUCH, InterCap, HOGraspNet, HIMO and CHAIRS from their sites: each layout, once, or an error."""

        def archive(names: List[str]) -> bytes:
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as zipped:
                for name in names:
                    zipped.writestr(name, name)
            return data.getvalue()

        params = io.BytesIO()
        with tarfile.open(fileobj=params, mode="w") as tar:
            info = tarfile.TarInfo("Date01_Sub01_backpack_back/info.json")
            info.size = 2
            tar.addfile(info, io.BytesIO(b"{}"))
        intercap_zip = archive(["01/01/Seg_0/res_2.pkl", "01/01/Seg_0/res_obj.pkl", "01/01/Seg_0/Mesh/0.ply"])
        served = {
            "behave-30fps-params-v1.tar": params.getvalue(),
            "objects.zip": archive(["objects/backpack/backpack.obj"]),
            "mocap_npz.zip": archive(["subject1_npz/a.npz"]),  # COUCH's: no top folder, as its meshes'
            "betas.zip": archive(["betas/subject1.pkl"]),
            "GraspNet_S1_2_Labeling_data.zip": archive(
                ["231023_S01_obj_01_grasp_22/trial_0/annotation/mas/mas_0.json"]
            ),
            "HOGraspNet_obj_models.zip": archive(["01_cracker_box/01_cracker_box.obj"]),
            "abc-1": archive(["AHOI_Data/DATA_FOLDER/human_pose.npy"]),  # CHAIRS's Drive file
            **{
                f"id-{f}": archive([f"{f}/S01T001.{e}"])
                for f, e in (("smplx", "npz"), ("object_pose", "npy"), ("text", "txt"))
            },
            "id-object_mesh": archive(["object_mesh/Apple.obj"]),  # HIMO's Drive files: each zip's one top folder
        }
        folder_page = "".join(  # HIMO's Drive folder, as its embedded view lists it
            f'<a href="https://drive.google.com/file/d/id-{f}/view"><div class="flip-entry-title">{f}.zip</div>'
            for f in ("joints", "smplx", "object_pose", "object_mesh", "text")
        ).encode()
        retrieved: List[str] = []

        def urlretrieve(url: str, path: Path):
            retrieved.append(url)
            drive = re.search(r"[?&]id=([\w-]+)", url)
            name = drive[1] if drive else url.split("?", maxsplit=1)[0].rsplit("/", 1)[-1]
            Path(path).write_bytes(served.get(name, b"ply"))
            return str(path), None

        links = (
            "https://dropbox/GraspNet_S1_2_Labeling_data.zip?dl=0\nhttps://dropbox/GraspNet_S2_2_Labeling_data.zip?dl=0"
        )
        lists = io.BytesIO()
        with zipfile.ZipFile(lists, "w") as zipped:
            zipped.writestr("urls/annotations.txt", links)
            zipped.writestr("urls/scanned_obj_3D_models.txt", "https://dropbox/HOGraspNet_obj_models.zip?dl=0")
        monkeypatch.setattr("urllib.request.urlretrieve", urlretrieve)
        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda url, timeout: io.BytesIO(folder_page if "embeddedfolderview" in url else lists.getvalue()),
        )

        def open_mpi(request, timeout):  # a login, then ranges of the zip
            ranged = request.get_header("Range")
            start, end = map(int, ranged[len("bytes=") :].split("-"))
            response = io.BytesIO(intercap_zip[start : end + 1])
            response.headers = {"Content-Type": "application/zip", "Content-Range": f"bytes 0-0/{len(intercap_zip)}"}
            response.geturl = lambda: "https://mpi/Res_Individuals/01.zip"  # type: ignore[method-assign]
            return response

        monkeypatch.setattr("urllib.request.build_opener", Mock(return_value=Mock(open=open_mpi)))
        for key in ("BEHAVE", "COUCH", "INTERCAP", "HOGRASPNET", "HIMO", "CHAIRS"):
            monkeypatch.delenv(f"{key}_DIR", raising=False)
        for key in ("INTERCAP_USERNAME", "HOGRASPNET_URLS", "HIMO_URL", "CHAIRS_URL"):
            monkeypatch.delenv(key, raising=False)
        found = {}
        for name, args, env in [
            ("behave", (), {}),
            ("couch", (), {}),
            ("intercap", ([1],), {"INTERCAP_USERNAME": "user", "INTERCAP_PASSWORD": "password"}),
            ("hograspnet", ([1],), {"HOGRASPNET_URLS": "https://dropbox/urls.zip?dl=0"}),
            ("himo", (), {"HIMO_URL": "https://drive.google.com/drive/folders/folder-1?usp=drive_link"}),
            ("chairs", (), {"CHAIRS_URL": "https://drive.google.com/file/d/abc-1/view?usp=sharing"}),
        ]:
            module = importlib.import_module(f"robokit.assets.datasets.{name}")
            monkeypatch.setattr(module, "DIR", self.root / name)
            if env:
                with pytest.raises(RuntimeError, match=next(iter(env))):
                    module.data_dir(*args)
            for key, value in env.items():
                monkeypatch.setenv(key, value)
            assert module.data_dir(*args) == module.data_dir(*args) == self.root / name  # the second: nothing fetched
            folder = self.root / name
            found[name] = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
        assert found == {
            "behave": ["objects/backpack/backpack.obj", "sequences/Date01_Sub01_backpack_back/info.json"],
            "couch": ["betas/subject1.pkl", "mocap/subject1_npz/a.npz", "objects/backpack/backpack.obj"],
            "intercap": ["01/01/Seg_0/res_2.pkl", *[f"objects/{i:02d}.ply" for i in range(1, 11)]],
            "hograspnet": [
                "labeling_data/231023_S01_obj_01_grasp_22/trial_0/annotation/mas/mas_0.json",
                "obj_scanned_models/01_cracker_box/01_cracker_box.obj",
            ],
            "himo": ["object_mesh/Apple.obj", "object_pose/S01T001.npy", "smplx/S01T001.npz", "text/S01T001.txt"],
            "chairs": ["AHOI_Data/DATA_FOLDER/human_pose.npy"],
        }
        assert retrieved[-1] == "https://drive.usercontent.google.com/download?id=abc-1&export=download&confirm=t"
        assert len(retrieved) == 2 + 3 + 10 + 2 + 4 + 1  # each archive and object mesh once; not HIMO's joints

    def test_grab_mirror(self, monkeypatch: pytest.MonkeyPatch):
        """GRAB from its HF mirror, without a login: MPI's flat folders, the mirror's other files left out."""
        grab = importlib.import_module("robokit.assets.datasets.grab")
        monkeypatch.setattr(grab, "DIR", self.root / "grab")
        for key in ("GRAB_DIR", "GRAB_USERNAME"):
            monkeypatch.delenv(key, raising=False)
        files = ["grab/s1/a.npz", "tools/subject_meshes/male/s1_rhand.ply", "tools/object_meshes/contact_meshes/b.ply"]

        def snapshot_download(repo_id, repo_type, revision, allow_patterns, local_dir):
            for name in [*files, "tools/subject_meshes/male/s1_lhand.ply"]:
                if any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns):
                    (local_dir / name).parent.mkdir(parents=True, exist_ok=True)
                    (local_dir / name).write_text(name)
            return str(local_dir)

        monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
        assert grab.data_dir() == self.root / "grab"
        found = sorted(str(p.relative_to(self.root / "grab")) for p in (self.root / "grab").rglob("*") if p.is_file())
        assert found == ["object_meshes/b.ply", "s1/a.npz", "subject_meshes/s1_rhand.ply"]
        assert sorted(p.name for p in (self.root / "grab").iterdir()) == sorted(grab.ARCHIVES)

    def test_amass_sources(self, monkeypatch: pytest.MonkeyPatch):
        amass = importlib.import_module("robokit.assets.datasets.amass")
        monkeypatch.setattr(amass, "DIR", self.root / "amass")
        for key in ("AMASS_DIR", "AMASS_USERNAME", "AMASS_PASSWORD"):
            monkeypatch.delenv(key, raising=False)
        mirror = Mock()  # the mirror's motion files, once per subset, even with a login
        monkeypatch.setattr("huggingface_hub.snapshot_download", mirror)
        opener = Mock()
        monkeypatch.setattr("urllib.request.build_opener", Mock(return_value=opener))
        monkeypatch.setenv("AMASS_USERNAME", "user")
        monkeypatch.setenv("AMASS_PASSWORD", "password")
        assert amass.smplh_dir(["SFU", "BMLrub"]) == amass.smplh_dir(["SFU"]) == self.root / "amass" / "raw"
        mirror.assert_called_once()
        assert mirror.call_args.kwargs["allow_patterns"] == [
            "raw/SFU/**/*_poses.npz",
            "raw/SFU/**/*_stageii.npz",
            "raw/BioMotionLab_NTroje/**/*_poses.npz",
            "raw/BioMotionLab_NTroje/**/*_stageii.npz",
        ]
        opener.open.assert_not_called()

        mirror.side_effect = OSError("mirror gone")  # a failed mirror without a login: its error
        monkeypatch.delenv("AMASS_USERNAME")
        with pytest.raises(OSError, match="mirror gone"):
            amass.smplh_dir(["CMU"])

        archive = io.BytesIO()  # with a login: MPI's archive, unpacked as it streams
        with tarfile.open(fileobj=archive, mode="w:bz2") as tar:
            info = tarfile.TarInfo("CMU/01/01_01_poses.npz")
            info.size = 3
            tar.addfile(info, io.BytesIO(b"npz"))
        response = MagicMock(headers={"Content-Type": "application/octet-stream"})
        response.__enter__.return_value = response
        response.read = io.BytesIO(archive.getvalue()).read
        opener.open.return_value = response
        monkeypatch.setenv("AMASS_USERNAME", "user")
        with pytest.warns(UserWarning, match="MPI"):
            assert (amass.smplh_dir(["CMU", "SFU"]) / "CMU/01/01_01_poses.npz").read_bytes() == b"npz"
        opener.open.assert_called_once()
        assert amass.smplh_dir(["CMU"]) == self.root / "amass" / "raw"  # done: no source again
        monkeypatch.setenv("AMASS_DIR", str(self.root / "local"))  # a local copy, as is
        assert amass.smplh_dir() == self.root / "local"
        assert mirror.call_count == 3
        opener.open.assert_called_once()
        self.fetch.assert_not_called()

    def test_smplx_dataset_path(self, monkeypatch: pytest.MonkeyPatch):
        from robokit.helpers.humanoid_retargeting.loaders import smplx

        load = Mock(return_value=SimpleNamespace())
        transforms = np.zeros((2, 1, 7), dtype=np.float32)
        monkeypatch.setattr(smplx, "load_smplx_file", load)
        monkeypatch.setattr(smplx, "get_smplx_motion", Mock(return_value=(transforms, 30.0)))
        monkeypatch.setattr(smplx, "get_body_models_dir", Mock(return_value=self.root / "body_models"))
        motion, result, fps = smplx.fetch_smplx_clip("datasets/sfu/0005/clip.npz", ["pelvis"], device="cpu")
        assert motion is load.return_value
        assert result is transforms
        assert fps == 30.0
        self.fetch.assert_called_once_with(["datasets/sfu/**"])
        load.assert_called_once_with(
            str(self.root / "datasets/sfu/0005/clip.npz"), str(self.root / "body_models"), device="cpu"
        )
        with pytest.raises(ValueError, match="datasets/<name>/<clip>"):
            smplx.fetch_smplx_clip("clip.npz", ["pelvis"])

    def test_streamed_releases(self, monkeypatch: pytest.MonkeyPatch):
        """HiPHI's and SPIDER's tarballs streamed from HF and HOI-M3's Drive files: the members asked for, each once."""
        import zstandard

        def tarball(names: List[str]) -> bytes:
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as tar:
                for name in names:
                    info = tarfile.TarInfo(name)
                    info.size = len(name)
                    tar.addfile(info, io.BytesIO(name.encode()))
            return data.getvalue()

        served = {
            "HiPHI_data_part_0001_of_0032.tar.zst": zstandard.ZstdCompressor().compress(
                tarball(["HiPHI/data/Bringing/carry/Bringing-carry_0001/motion_actor.bvh"])
            ),
            "retarget_full.tar.gz": gzip.compress(tarball(["processed/a/0/x.npz", "processed/a/0/x.mp4"])),
        }
        opened: List[str] = []

        def open_file(path: str, mode: str, block_size: int):
            opened.append(path)
            return io.BytesIO(served[path.rsplit("/", 1)[-1]])

        def snapshot_download(repo_id, repo_type, revision, allow_patterns, local_dir):
            (Path(local_dir) / "metadata").mkdir(parents=True)
            (Path(local_dir) / "metadata/hiphi_metadata.csv").write_text("motion_id")
            (Path(local_dir) / ".cache").mkdir()  # huggingface_hub's records: not kept
            (Path(local_dir) / ".cache/LICENSE.md.metadata").write_text("sha")

        monkeypatch.setattr("huggingface_hub.HfFileSystem", Mock(return_value=Mock(open=open_file)))
        monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
        hiphi, spider, hoi_m3 = (
            importlib.import_module(f"robokit.assets.datasets.{n}") for n in ("hiphi", "spider", "hoi_m3")
        )
        for module in (hiphi, spider, hoi_m3):
            monkeypatch.setattr(module, "DIR", self.root / module.__name__.rsplit(".", 1)[-1])
        assert hiphi.data_dir([1]) == hiphi.data_dir([1]) == self.root / "hiphi"
        assert spider.release_dir() == spider.release_dir() == self.root / "spider"
        drive = {  # folder: its entries, (id, name), as Drive lists them; a file id: its bytes
            hoi_m3.FOLDER: [(name, name) for name in hoi_m3.TOP]
            + [("smplx", "smplx_with_distortion"), ("object", "object_with_distortion"), ("meshes", "scanned_object")],
            "smplx": [("new", "s1_person0.npz"), ("old", "s1_person0.npz"), ("other", "s2_person0.npz")],
            "object": [("pose", "s1_object.npz"), ("readme", "README.md")],
            "meshes": [("box", "box"), ("raw", "raw_box")],
            "box": [("mesh", "box_simplified_transformed.obj"), ("scan", "box.obj")],
            "raw": [("rawscan", "rawbox.obj")],
        }
        urls: List[str] = []

        def urlopen(url: str, timeout: float):
            urls.append(url)
            key = url.split("id=")[1].split("&", maxsplit=1)[0]
            page = "".join(f'<a href="https://drive.google.com/file/d/{i}/view"><div class="flip-entry-title">{n}</div>'
                           for i, n in drive[key]) if key in drive else key  # fmt: skip
            response = io.BytesIO(page.encode())
            response.headers = {"Content-Type": "application/octet-stream"}  # type: ignore[attr-defined]
            return response

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        assert hoi_m3.data_dir(["s1"]) == self.root / "hoi_m3"
        count = len(urls)
        assert hoi_m3.data_dir(["s1"]) == self.root / "hoi_m3"
        assert len(urls) == count  # the warm path lists nothing
        found = {}
        for name in ("hiphi", "spider", "hoi_m3"):
            files = (self.root / name).rglob("*")
            found[name] = sorted(
                str(p.relative_to(self.root / name)) for p in files if p.is_file() and ".done" not in p.parts
            )
        assert found == {
            "hiphi": ["data/Bringing/carry/Bringing-carry_0001/motion_actor.bvh", "metadata/hiphi_metadata.csv"],
            "spider": ["processed/a/0/x.npz"],
            "hoi_m3": [
                "README_V2.md",
                "dataset_information.json",
                "object_index.json",
                "object_with_distortion/README.md",
                "object_with_distortion/s1_object.npz",
                "scanned_object/box/box_simplified_transformed.obj",
                "smplx_with_distortion/s1_person0.npz",
            ],
        }
        assert (self.root / "hoi_m3/smplx_with_distortion/s1_person0.npz").read_text() == "new"  # Drive's newest
        assert len(opened) == 2  # each tarball once
