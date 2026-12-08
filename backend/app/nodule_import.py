"""Attach a user-supplied binary contour to the exact CT it identifies."""
from hashlib import sha256
from math import prod
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED, ZIP_STORED

import numpy as np

from .volumes import GEOMETRY_KEYS, MAX_VOXELS, VolumeError, read_npz


def write_imported_contour(folder: Path, ct: Path, contour: Path, role: str):
    allowed = {"mask.npy", "ct_sha256.npy", *(f"{key}.npy" for key in GEOMETRY_KEYS)}
    try:
        with ZipFile(contour) as archive:
            files = archive.infolist()
            if len(files) != len(allowed) or {item.filename for item in files} != allowed:
                raise VolumeError("Expected mask, ct_sha256, spacing_xyz, origin_xyz and direction_xyz.")
            for item in files:
                limit = MAX_VOXELS + 4096 if item.filename == "mask.npy" else 8192
                if item.file_size > limit or item.compress_type not in (ZIP_DEFLATED, ZIP_STORED):
                    raise VolumeError("A contour array exceeds the supported import limits.")
                with archive.open(item) as stream:
                    header = np.lib.format.read_magic(stream)
                    if header not in ((1, 0), (2, 0)):
                        raise VolumeError("Unsupported NumPy array header.")
                    read_header = (np.lib.format.read_array_header_1_0 if header == (1, 0)
                                   else np.lib.format.read_array_header_2_0)
                    shape, _, dtype = read_header(stream, max_header_size=4096)
                    if dtype.hasobject or item.file_size != stream.tell() + prod(shape) * dtype.itemsize:
                        raise VolumeError("Invalid contour array size or type.")
        digest = sha256(ct.read_bytes()).hexdigest()
        volume = read_npz(ct, "hu")
        with np.load(contour, allow_pickle=False, max_header_size=4096) as arrays:
            identity = arrays["ct_sha256"].item()
            if isinstance(identity, bytes):
                identity = identity.decode("ascii")
            if identity != digest:
                raise VolumeError("Contour references a different CT. Use the exact CT from this scan and revision.")
            mask = arrays["mask"]
            if mask.dtype != bool or mask.shape != volume.data.shape or not mask.any():
                raise VolumeError("Expected a nonempty boolean mask on the exact CT grid.")
            geometry = {key: np.asarray(getattr(volume, key)) for key in GEOMETRY_KEYS}
            if any(not np.array_equal(arrays[key], value) for key, value in geometry.items()):
                raise VolumeError("Contour geometry does not match this CT.")
    except VolumeError:
        raise
    except (OSError, BadZipFile, EOFError, RuntimeError, ValueError, UnicodeError, NotImplementedError) as error:
        raise VolumeError("Could not read the prepared contour NPZ.") from error

    publish_contour(folder, digest, mask, geometry,
                    "User-supplied contour on this " + ("baseline CT" if role == "earlier" else "forecast revision"))

def publish_contour(folder, digest, mask, geometry, provenance):
    # The web app runs with the project's Python environment. The conforming mesh
    # writer is shared by CT shells, branch masks and contour surfaces.
    from src.mesh import write_mesh
    out = folder / "internal-anatomy"
    out.mkdir(parents=True, exist_ok=True)
    record = out / "layers.json"
    data = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {"layers": {}}
    if data.get("source_sha256", digest) != digest:
        raise VolumeError("Existing anatomy belongs to a different CT.")
    tmp = out / "nodule_surface.tmp.ply"
    write_mesh(tmp, mask, **{key: np.asarray(value) for key, value in geometry.items()})
    tmp.replace(out / "nodule_surface.ply")
    data["source_sha256"] = digest
    data["layers"]["nodule_surface"] = {
        "file": "nodule_surface.ply",
        "segmentation": provenance,
    }
    staged = out / "layers.tmp"
    staged.write_text(json.dumps(data), encoding="utf-8")
    staged.replace(record)
