"""Build local anatomy meshes from a named CT and optional verified contour."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import SimpleITK as sitk

from src.measure_internal_anatomy import segment
from src.mesh import write_mesh

GEOMETRY = ("spacing_xyz", "origin_xyz", "direction_xyz")


def build(ct, output, contour=None, contour_source=None, contour_only=False):
    started = time.perf_counter()
    digest = sha256(ct.read_bytes()).hexdigest()
    with np.load(ct, allow_pickle=False) as arrays:
        hu = arrays["hu"]
        geometry = {name: arrays[name] for name in GEOMETRY}
    image = sitk.GetImageFromArray(hu.astype(np.float32))
    image.SetSpacing(geometry["spacing_xyz"].tolist())
    image.SetOrigin(geometry["origin_xyz"].tolist())
    image.SetDirection(geometry["direction_xyz"].ravel().tolist())
    reference = None
    if contour:
        with np.load(contour, allow_pickle=False) as arrays:
            if str(arrays["ct_sha256"].item()) != digest:
                raise ValueError("Contour does not identify the exact source CT.")
            reference = arrays["mask"]
            if (reference.shape != hu.shape or reference.dtype != bool or not reference.any()
                    or any(not np.array_equal(arrays[name], geometry[name]) for name in GEOMETRY)):
                raise ValueError("Expected a nonempty binary contour on the exact CT grid.")
    output.mkdir(parents=True, exist_ok=True)
    provenance = f"TotalSegmentator {version('TotalSegmentator')} lung_vessels on this CT"
    with TemporaryDirectory(prefix=".segment-", dir=output) as scratch:
        masks = {} if contour_only else segment(image, Path(scratch))
        layers = {}
        existing = output / "layers.json"
        if existing.is_file():
            record = json.loads(existing.read_text(encoding="utf-8"))
            if record["source_sha256"] != digest:
                raise ValueError("Existing meshes belong to a different CT.")
            layers.update(record["layers"])
        for name, mask, source in [
            ("airways", masks.get("airways"), provenance),
            ("pulmonary_vessels", masks.get("vessels"), provenance),
            ("nodule_surface", reference, contour_source),
        ]:
            if mask is None or not mask.any():
                continue
            filename = f"{name}.ply"
            vertices, faces = write_mesh(output / filename, mask, **geometry)
            layers[name] = {"file": filename, "segmentation": source,
                            "vertices": vertices, "faces": faces}
        result = {"source_sha256": digest, "seconds": round(time.perf_counter()-started, 2), "layers": layers}
        metadata = output / "layers.tmp"
        metadata.write_text(json.dumps(result, indent=2), encoding="utf-8")
        metadata.replace(output / "layers.json")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ct", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--contour", type=Path)
    parser.add_argument("--contour-source")
    parser.add_argument("--contour-only", action="store_true")
    args = parser.parse_args()
    if bool(args.contour) != bool(args.contour_source):
        parser.error("Provide both a verified contour and its source, or neither.")
    if args.contour_only and not args.contour:
        parser.error("--contour-only requires a verified contour.")
    print(json.dumps(build(args.ct, args.output, args.contour, args.contour_source, args.contour_only)), flush=True)
