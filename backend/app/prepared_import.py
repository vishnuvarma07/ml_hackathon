"""Bounded local import of a single, prepared CT volume."""
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED

import numpy as np

from .volumes import GEOMETRY_KEYS, MAX_VOXELS, VolumeError, describe, make_volume, write_npz

MAX_UPLOAD = 128 * 1024 * 1024
MAX_AXIS = 512
KEYS = {"hu.npy", *(f"{key}.npy" for key in GEOMETRY_KEYS)}


def prepared_volume(path: Path):
    arrays = {}
    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
            if len(members) != len(KEYS) or {member.filename for member in members} != KEYS:
                raise VolumeError("Expected only hu, spacing_xyz, origin_xyz and direction_xyz arrays.")
            for member in members:
                is_hu = member.filename == "hu.npy"
                limit = MAX_VOXELS * 4 + 4096 if is_hu else 8192
                if member.file_size > limit or member.compress_type not in (ZIP_STORED, ZIP_DEFLATED):
                    raise VolumeError("An array exceeds the supported import limits.")
                with archive.open(member) as array:
                    version = np.lib.format.read_magic(array)
                    readers = {(1, 0): np.lib.format.read_array_header_1_0,
                               (2, 0): np.lib.format.read_array_header_2_0}
                    if version not in readers:
                        raise VolumeError("Unsupported NumPy array header version.")
                    shape, _, dtype = readers[version](array, max_header_size=4096)
                    if dtype.kind not in "fiu" or dtype.itemsize > (4 if is_hu else 8):
                        raise VolumeError("Expected numeric HU (up to 32-bit) and geometry arrays.")
                    if is_hu:
                        if len(shape) != 3 or any(not 0 < axis <= MAX_AXIS for axis in shape) or prod(shape) > MAX_VOXELS:
                            raise VolumeError("Expected a 3D CT of at most 30 million voxels, with up to 512 per axis.")
                    elif shape != ((3, 3) if member.filename == "direction_xyz.npy" else (3,)):
                        raise VolumeError("Invalid CT geometry array shape.")
                    if member.file_size != array.tell() + prod(shape) * dtype.itemsize:
                        raise VolumeError("Array dimensions do not match its stored length.")
                with archive.open(member) as array:
                    arrays[member.filename[:-4]] = np.lib.format.read_array(
                        array, allow_pickle=False, max_header_size=4096)
    except VolumeError:
        raise
    except (OSError, EOFError, ValueError, BadZipFile, NotImplementedError, RuntimeError, OverflowError) as exc:
        raise VolumeError("Could not read the prepared NPZ. Check that it is a valid NumPy archive.") from exc

    if not np.allclose(arrays["spacing_xyz"], 2.0, atol=1e-4, rtol=0) or not np.allclose(
        arrays["direction_xyz"], np.eye(3), atol=1e-4, rtol=0
    ):
        raise VolumeError("Use a 2 mm isotropic CT in LPS orientation. Run the LungTwin preprocessor first.")
    return make_volume(**{key: arrays[key] for key in GEOMETRY_KEYS}, data=arrays["hu"])


def add_baseline_surface(folder: Path, manifest: dict, adapter):
    surface = adapter.extract_surface(
        folder / "earlier.npz", folder / "baseline_lung.ply",
        "Automatic lung mask and marching cubes on the imported baseline CT",
    )
    manifest["baseline_surface"] = surface
    if surface["status"] == "ok":
        manifest.setdefault("layers", {}).setdefault("earlier", {})["lung_surface"] = {
            "file": "baseline_lung.ply", "segmentation": surface["segmentation"],
        }
    return surface


def publish_import(data_dir: Path, path: Path, label: str, adapter):
    volume = prepared_volume(path)
    case_id = f"import-{uuid4().hex}"
    cases = data_dir / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    manifest = {
        "contract_version": 1, "label": label, "synthetic": False, "imported": True,
        "description": "Imported baseline CT. A real follow-up is required to measure forecast error.",
        "volumes": {"earlier": {"file": "earlier.npz", "key": "hu"}},
    }
    with TemporaryDirectory(prefix=".baseline-", dir=data_dir) as temp:
        staged = Path(temp) / "case"
        staged.mkdir()
        write_npz(staged / "earlier.npz", volume)
        surface = add_baseline_surface(staged, manifest, adapter)
        (staged / "case.json").write_text(json.dumps(manifest), encoding="utf-8")
        staged.rename(cases / case_id)
    return {"case_id": case_id, "label": label, "synthetic": False, "imported": True,
            "reference": describe(volume, [0, 0, 0]), "baseline_surface": surface}
