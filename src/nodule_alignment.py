"""Compare rigid alignment with a local translation fitted on surrounding anatomy."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize
import SimpleITK as sitk


def refine(earlier, later, covered, center, spacing, inner_mm):
    half = int(np.ceil(32 / min(spacing)))
    bounds = [(max(0, int(c)-half), min(n, int(c)+half+1))
              for c,n in zip(center, earlier.shape)]
    grid = np.indices(tuple(b-a for a,b in bounds), dtype=float)
    grid += np.asarray([a for a,_ in bounds])[:, None, None, None]
    distance = np.linalg.norm((grid-center[:, None, None, None])*spacing[:, None, None, None], axis=0)
    xyz = grid[:, (distance >= inner_mm) & (distance <= 32)]
    fixed = earlier[tuple(xyz.astype(int))].clip(-1000, 250)
    fixed -= fixed.mean()
    coverage = covered.astype(np.uint8)

    def loss(shift):
        locations = xyz + (np.asarray(shift)/spacing)[:, None]
        if ndimage.map_coordinates(coverage, locations, order=0).mean() < 0.95:
            return 2.
        moved = ndimage.map_coordinates(later, locations, order=1).clip(-1000, 250)
        moved -= moved.mean()
        norm = np.linalg.norm(fixed)*np.linalg.norm(moved)
        return -float(fixed @ moved / norm) if norm else 2.

    zero = np.zeros(3)
    initial = loss(zero)
    if initial >= 2:
        return zero
    result = optimize.minimize(loss, zero, method="Powell", bounds=[(-10,10)]*3,
                               options={"maxiter": 20, "xtol": 0.2})
    return result.x if result.fun < initial-0.02 and np.linalg.norm(result.x) <= 10 else zero


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = {r["patient_id"]: r for r in json.loads(args.manifest.read_text())}
    records = []
    for label in json.loads(args.audit.read_text())["links"]:
        case = manifest[label["patient_id"]]
        if case["preprocessing_status"] != "ready" or label["status"] != "verified":
            continue
        path = Path(case["path"])
        t0 = np.asarray(label["t0_center_lps"])
        with np.load(path, allow_pickle=False) as data:
            direction = data["direction_xyz"]
            spacing = data["spacing_xyz"]
            center = (np.linalg.solve(direction, t0-data["origin_xyz"])/spacing)[::-1]
            shift = refine(data["hu"], data["later"], data["covered"], center,
                           spacing[::-1], max(12., label["t0_box_span_mm"]/2+5))
        rigid = sitk.ReadTransform(str(path.with_suffix(".h5"))).GetInverse()
        t1 = np.asarray(rigid.TransformPoint(tuple(label["t1_center_lps"])))
        before = float(np.linalg.norm(t1-t0))
        after = float(np.linalg.norm(t1-direction@shift[::-1]-t0))
        records.append(dict(case=label["case"], rigid_mm=before, local_mm=after))
    before, after = (np.asarray([r[k] for r in records]) for k in ("rigid_mm", "local_mm"))
    summary = dict(pairs=len(records), median_rigid_mm=float(np.median(before)),
                   median_local_mm=float(np.median(after)), rigid_within_8mm=int((before<=8).sum()),
                   local_within_8mm=int((after<=8).sum()), improved=int((after<before).sum()),
                   worsened=int((after>before).sum()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary | {"pairs_detail": records}, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
