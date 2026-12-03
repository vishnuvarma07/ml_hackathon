"""Export a lung surface from a LungTwin CT volume in physical LPS millimeters."""
import argparse
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

from .preprocess import lung_mask


def surface(mask, spacing_xyz, origin_xyz, direction_xyz):
    padded = np.pad(mask, 1)
    vertices, faces, _, _ = marching_cubes(padded, level=0.5, allow_degenerate=False)
    xyz = (vertices[:, ::-1] - 1) * spacing_xyz
    points = xyz @ direction_xyz.T + origin_xyz
    # Use outward winding after converting Z/Y/X indices to physical X/Y/Z.
    centered = points - points.mean(axis=0)
    a, b, c = centered[faces].transpose(1, 0, 2)
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1]
    return points, faces


def write_mesh(path, mask, spacing_xyz, origin_xyz, direction_xyz):
    vertices, faces = surface(mask, spacing_xyz, origin_xyz, direction_xyz)
    header = (f"ply\nformat binary_little_endian 1.0\ncomment Coordinates: LPS millimeters\n"
              f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
              f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
    records = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    records["count"] = 3
    records["indices"] = faces
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        stream.write(vertices.astype("<f4").tobytes())
        stream.write(records.tobytes())
    return len(vertices), len(faces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.volume, allow_pickle=False) as data:
        counts = write_mesh(args.output, lung_mask(data["hu"]), data["spacing_xyz"],
                            data["origin_xyz"], data["direction_xyz"])
    print(f"Exported {counts[0]:,} vertices and {counts[1]:,} triangles")


if __name__ == "__main__":
    main()
