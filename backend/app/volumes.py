"""CT volume loading, geometry checks and wire encoding.

Every volume of a case is placed on the case's reference grid, which is the
earlier scan's grid. A volume may be the full grid or an axis-aligned crop of
it (same spacing and direction, origin on a voxel of the reference grid).
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

HU_LOW, HU_HIGH = -1024, 3071
MAX_VOXELS = 30_000_000
GEOMETRY_KEYS = ("spacing_xyz", "origin_xyz", "direction_xyz")


class VolumeError(ValueError):
    """A volume file is missing, malformed or not on the reference grid."""


@dataclass(frozen=True)
class Volume:
    data: np.ndarray            # Z/Y/X
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float]
    direction_xyz: tuple[tuple[float, ...], ...]

    @property
    def shape_zyx(self) -> list[int]:
        return [int(n) for n in self.data.shape]


def read_npz(path: Path, key: str) -> Volume:
    return _read_npz_cached(str(path), key, path.stat().st_mtime_ns if path.exists() else 0)


@lru_cache(maxsize=16)
def _read_npz_cached(path: str, key: str, _mtime: int) -> Volume:
    file = Path(path)
    if not file.is_file():
        raise VolumeError(f"Volume file not found: {file.name}")
    try:
        with np.load(file, allow_pickle=False) as npz:
            missing = [k for k in (key, *GEOMETRY_KEYS) if k not in npz.files]
            if missing:
                raise VolumeError(f"{file.name} is missing arrays: {', '.join(missing)}")
            data = npz[key]
            geometry = {k: np.asarray(npz[k], dtype=np.float64) for k in GEOMETRY_KEYS}
    except (OSError, ValueError) as error:
        if isinstance(error, VolumeError):
            raise
        raise VolumeError(f"Could not read {file.name}: {error}") from error
    return make_volume(data, **geometry, name=f"{file.name}:{key}")


def make_volume(data, spacing_xyz, origin_xyz, direction_xyz, name="volume") -> Volume:
    data = np.asarray(data)
    spacing = np.asarray(spacing_xyz, dtype=np.float64)
    origin = np.asarray(origin_xyz, dtype=np.float64)
    direction = np.asarray(direction_xyz, dtype=np.float64).reshape(3, 3)
    if data.ndim != 3 or data.size == 0 or data.size > MAX_VOXELS:
        raise VolumeError(f"{name}: expected a non-empty 3D array, got shape {data.shape}")
    if data.dtype != bool and not np.isfinite(data).all():
        raise VolumeError(f"{name}: contains NaN or infinite values")
    if spacing.shape != (3,) or (spacing <= 0).any() or origin.shape != (3,) or not np.isfinite(origin).all():
        raise VolumeError(f"{name}: invalid spacing or origin")
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4):
        raise VolumeError(f"{name}: direction matrix is not orthonormal")
    return Volume(data, tuple(spacing.tolist()), tuple(origin.tolist()),
                  tuple(tuple(r) for r in direction.tolist()))


def offset_on(reference: Volume, volume: Volume, name: str) -> list[int]:
    """Voxel offset (Z/Y/X) of `volume` inside `reference`'s grid."""
    if not np.allclose(volume.spacing_xyz, reference.spacing_xyz, atol=1e-3):
        raise VolumeError(f"{name}: spacing {volume.spacing_xyz} differs from reference {reference.spacing_xyz}")
    ref_dir = np.asarray(reference.direction_xyz)
    if not np.allclose(volume.direction_xyz, ref_dir, atol=1e-4):
        raise VolumeError(f"{name}: orientation differs from the reference grid")
    delta = np.asarray(volume.origin_xyz) - np.asarray(reference.origin_xyz)
    index_xyz = (ref_dir.T @ delta) / np.asarray(reference.spacing_xyz)
    rounded = np.round(index_xyz)
    if not np.allclose(index_xyz, rounded, atol=0.02):
        raise VolumeError(f"{name}: origin is not on a voxel of the reference grid")
    offset = [int(v) for v in rounded[::-1]]
    for start, size, total in zip(offset, volume.shape_zyx, reference.shape_zyx):
        if start + size <= 0 or start >= total:
            raise VolumeError(f"{name}: crop lies entirely outside the reference grid")
    return offset


def encode(volume: Volume) -> tuple[bytes, str]:
    """Little-endian C-order Z/Y/X bytes: int16 HU, or uint8 for masks."""
    if volume.data.dtype == bool:
        return volume.data.astype(np.uint8).tobytes(order="C"), "uint8"
    hu = np.clip(np.rint(volume.data), HU_LOW, HU_HIGH).astype("<i2")
    return hu.tobytes(order="C"), "int16"


def describe(volume: Volume, offset_zyx: list[int]) -> dict:
    return {
        "shape_zyx": volume.shape_zyx,
        "spacing_xyz_mm": list(volume.spacing_xyz),
        "origin_xyz_mm": list(volume.origin_xyz),
        # Columns are the physical directions of the X, Y, Z voxel axes (LPS). The viewer enables
        # nodule jumps and off-plane distances only for the identity matrix in this release.
        "direction_xyz": [list(row) for row in volume.direction_xyz],
        "offset_zyx": offset_zyx,
        "dtype": "uint8" if volume.data.dtype == bool else "int16",
        "unit": "mask" if volume.data.dtype == bool else "HU",
    }


def write_npz(path: Path, volume: Volume, key: str = "hu") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **{key: volume.data},
                        spacing_xyz=np.asarray(volume.spacing_xyz),
                        origin_xyz=np.asarray(volume.origin_xyz),
                        direction_xyz=np.asarray(volume.direction_xyz))
    temp.replace(path)
