"""Write a clearly labeled SYNTHETIC test case (no patient data) to demo_data/cases/.

    python scripts/make_synthetic_case.py            # from backend/

The phantom is a simple geometric chest: body, two lungs, spine, heart and one
"nodule" that is larger in the synthetic follow-up. It exists only to exercise the
pipeline. It also writes a synthetic 3D crop in the predicted slot, labeled as a
test fixture, so the crop rendering path can be checked without a model.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import load_settings  # noqa: E402
from app.volumes import make_volume, write_npz  # noqa: E402

SHAPE = (96, 112, 128)          # Z/Y/X
SPACING = (2.0, 2.0, 2.0)       # X/Y/Z mm
ORIGIN = (-128.0, -112.0, -96.0)
DIRECTION = np.eye(3)


def tube(points_zyx, radius: float) -> np.ndarray:
    """Voxels within `radius` of a polyline given in Z/Y/X voxel coordinates."""
    grid = np.stack(np.indices(SHAPE, dtype=np.float32), axis=-1)
    mask = np.zeros(SHAPE, dtype=bool)
    for a, b in zip(points_zyx[:-1], points_zyx[1:]):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        ab = b - a
        t = np.clip(((grid - a) @ ab) / float(ab @ ab), 0, 1)
        mask |= np.linalg.norm(grid - (a + t[..., None] * ab), axis=-1) <= radius
    return mask


def anatomy() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic airway tree and pulmonary vessels (masks), shared by both time points."""
    cz, cy, cx = (n / 2 for n in SHAPE)
    carina = (cz + 18, cy - 8, cx)
    airways = tube([(SHAPE[0] - 1, cy - 8, cx), carina], 4.0)
    vessels = np.zeros(SHAPE, dtype=bool)
    for side in (-1, 1):
        airways |= tube([carina, (cz + 6, cy - 4, cx + side * 22), (cz - 8, cy - 2, cx + side * 28)], 2.5)
        hilum = (cz, cy, cx + side * 16)
        for end in ((cz + 22, cy - 20, cx + side * 36), (cz - 16, cy + 14, cx + side * 36),
                    (cz + 30, cy, cx + side * 28), (cz - 28, cy + 4, cx + side * 30)):
            vessels |= tube([hilum, end], 1.6)
    return airways, vessels & ~airways


def nodule_mask(radius: float) -> np.ndarray:
    z, y, x = np.indices(SHAPE, dtype=np.float32)
    cz, cy, cx = (n / 2 for n in SHAPE)
    return (x - cx - 30) ** 2 + (y - cy + 6) ** 2 + (z - cz - 10) ** 2 <= radius ** 2


def phantom(nodule_radius_vox: float, seed: int) -> np.ndarray:
    z, y, x = np.indices(SHAPE, dtype=np.float32)
    cz, cy, cx = (n / 2 for n in SHAPE)
    hu = np.full(SHAPE, -1000.0, dtype=np.float32)
    body = ((x - cx) / 58) ** 2 + ((y - cy) / 44) ** 2 <= 1
    hu[body] = 30
    for side in (-1, 1):
        lung = (((x - cx - side * 26) / 20) ** 2 + ((y - cy + 2) / 30) ** 2
                + ((z - cz) / 40) ** 2) <= 1
        hu[lung & body] = -850
    heart = ((x - cx + 6) / 16) ** 2 + ((y - cy + 10) / 14) ** 2 + ((z - cz + 12) / 18) ** 2 <= 1
    hu[heart] = 40
    spine = ((x - cx) / 7) ** 2 + ((y - cy - 33) / 7) ** 2 <= 1
    hu[spine & body] = 400
    nodule = nodule_mask(nodule_radius_vox)
    airways, vessels = anatomy()
    hu[vessels & body] = 40
    hu[airways & body] = -1000
    hu[nodule] = 20
    rng = np.random.default_rng(seed)
    hu[body] += rng.normal(0, 12, size=int(body.sum())).astype(np.float32)
    return hu


def write_surface(path: Path, mask: np.ndarray) -> None:
    """Binary PLY in LPS millimetres, same format as Kai's src.mesh.write_mesh."""
    from skimage.measure import marching_cubes
    vertices, faces, _, _ = marching_cubes(np.pad(mask, 1), level=0.5, allow_degenerate=False)
    points = (vertices[:, ::-1] - 1) * np.asarray(SPACING) @ DIRECTION.T + np.asarray(ORIGIN)
    header = (f"ply\nformat binary_little_endian 1.0\ncomment Coordinates: LPS millimeters\n"
              f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    records = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    records["count"], records["indices"] = 3, faces
    path.write_bytes(header.encode("ascii") + points.astype("<f4").tobytes() + records.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", default="synthetic-phantom")
    parser.add_argument("--no-crop-fixture", action="store_true")
    args = parser.parse_args()
    folder = load_settings().data_dir / "cases" / args.case_id
    earlier = phantom(3.0, seed=1)
    actual = phantom(5.0, seed=2)
    _, y, x = np.indices(SHAPE, dtype=np.float32)
    inside = ((x - SHAPE[2] / 2) / 58) ** 2 + ((y - SHAPE[1] / 2) / 44) ** 2 <= 1
    airway_mask, vessel_mask = anatomy()
    lung = (earlier < -500) & inside & ~airway_mask
    # Mimic a follow-up whose field of view misses the top slices: no data there.
    covered = np.ones(SHAPE, dtype=bool)
    covered[-10:] = False
    actual[~covered] = -1000
    geometry = dict(spacing_xyz=SPACING, origin_xyz=ORIGIN, direction_xyz=DIRECTION)
    write_npz(folder / "earlier.npz", make_volume(earlier, **geometry))
    write_npz(folder / "actual.npz", make_volume(actual, **geometry))
    write_npz(folder / "lung.npz", make_volume(lung, **geometry), key="mask")
    write_npz(folder / "covered.npz", make_volume(covered, **geometry), key="mask")
    manifest = {
        "contract_version": 1,
        "label": "SYNTHETIC phantom (test data)",
        "synthetic": True,
        "description": ("Geometric phantom generated by backend/scripts/make_synthetic_case.py. "
                        "No patient data. Use only to test loading and display."),
        "volumes": {
            "earlier": {"file": "earlier.npz", "key": "hu"},
            "actual": {"file": "actual.npz", "key": "hu"},
        },
        "masks": {"lung": {"file": "lung.npz", "key": "mask"},
                  "covered": {"file": "covered.npz", "key": "mask"}},
        "measured_metrics": None,
    }
    if not args.no_crop_fixture:
        start = np.array([24, 28, 70])            # Z/Y/X voxel offset of the crop
        size = np.array([48, 48, 48])
        crop = actual[tuple(slice(s, s + n) for s, n in zip(start, size))].clip(-1000, 400)
        crop_origin = np.asarray(ORIGIN) + start[::-1] * np.asarray(SPACING)
        write_npz(folder / "fixture_crop.npz",
                  make_volume(crop, SPACING, crop_origin, DIRECTION))
        manifest["volumes"]["predicted"] = {
            "file": "fixture_crop.npz", "key": "hu",
            "provenance": {"source": "synthetic_fixture",
                           "note": "Synthetic 48³ crop copied from the synthetic follow-up. NOT a model output."},
        }
    # Lung surfaces for the 3D view. The synthetic case has no forecast surface on purpose:
    # its "prediction" is a labeled test crop, not a model output.
    actual_lung = (actual < -500) & inside & covered & ~airway_mask
    write_surface(folder / "earlier.ply", lung)
    write_surface(folder / "actual.ply", actual_lung)
    manifest["meshes"] = {"earlier": {"file": "earlier.ply"}, "actual": {"file": "actual.ply"}}
    # Anatomy layers. The forecast deliberately has no vessels or lung surface (missing-layer path);
    # its airways are the baseline airways, labeled as a baseline reference.
    write_surface(folder / "airways.ply", airway_mask & inside)
    write_surface(folder / "vessels.ply", vessel_mask & inside)
    write_surface(folder / "actual_vessels.ply", vessel_mask & inside & covered)
    nodule_mm = [ORIGIN[i] + idx * SPACING[i] for i, idx in enumerate((SHAPE[2] / 2 + 30, SHAPE[1] / 2 - 6,
                                                                         SHAPE[0] / 2 + 10))]
    # F1 is linked across scans; the follow-up marker sits a few mm away (rigid alignment residual),
    # so it is off the baseline-centred plane. F2 is baseline-only (missing follow-up marker).
    # F3 is follow-up-only and lies in the slices the follow-up does not cover (jump disabled).
    shifted = [nodule_mm[0] + 2.4, nodule_mm[1] + 5.1, nodule_mm[2] + 2.8]
    second = [ORIGIN[0] + 40 * SPACING[0], ORIGIN[1] + 60 * SPACING[1], ORIGIN[2] + 40 * SPACING[2]]
    uncovered = [ORIGIN[0] + 70 * SPACING[0], ORIGIN[1] + 56 * SPACING[1], ORIGIN[2] + 92 * SPACING[2]]
    (folder / "nodules.json").write_text(json.dumps({"coordinate_frame": "LPS_mm", "points": [
        {"xyz_mm": nodule_mm, "label": "SYNTHETIC test marker", "finding_id": "F1"},
        {"xyz_mm": second, "label": "SYNTHETIC baseline-only marker", "finding_id": "F2"}]}), encoding="utf-8")
    (folder / "actual_nodules.json").write_text(json.dumps({"coordinate_frame": "LPS_mm", "points": [
        {"xyz_mm": shifted, "label": "SYNTHETIC test marker", "finding_id": "F1"},
        {"xyz_mm": uncovered, "label": "SYNTHETIC marker outside coverage", "finding_id": "F3"}]}),
        encoding="utf-8")
    write_surface(folder / "earlier_nodule.ply", nodule_mask(3))
    write_surface(folder / "actual_nodule.ply", nodule_mask(5) & covered)
    synthetic = "synthetic phantom geometry (test only)"
    manifest["layers"] = {
        "earlier": {"nodule_surface": {"file": "earlier_nodule.ply", "segmentation": synthetic},
                    "airways": {"file": "airways.ply", "segmentation": synthetic},
                    "pulmonary_vessels": {"file": "vessels.ply", "segmentation": synthetic},
                    "nodule_markers": {"file": "nodules.json", "segmentation": synthetic,
                                       "label": "Nodule markers (SYNTHETIC)"}},
        "predicted": ({} if args.no_crop_fixture else
                      {"airways": {"file": "airways.ply", "segmentation": synthetic, "derived_from": "earlier"}}),
        "actual": {"nodule_surface": {"file": "actual_nodule.ply", "segmentation": synthetic},
                   "airways": {"file": "airways.ply", "segmentation": synthetic},
                   "nodule_markers": {"file": "actual_nodules.json", "segmentation": synthetic,
                                      "label": "Nodule markers (SYNTHETIC)",
                                      "note": "Observed on the follow-up, registered to the baseline grid"},
                   "pulmonary_vessels": {"file": "actual_vessels.ply", "segmentation": synthetic}},
    }
    (folder / "case.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote synthetic case to {folder}")


if __name__ == "__main__":
    main()
