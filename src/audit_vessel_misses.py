"""Sample peripheral vessel disagreements on the frozen annual development cases."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.morphology import skeletonize

from src import peripheral_branch_trial as branch
from src.measure_internal_anatomy import native_points, physical, segment
from src.target_cycle import read, save
from src.validate_branch_blend import ROOT as CACHE

ROOT = Path("reports/vessel-miss-audit")
MATCHED = Path("reports/stable-loss-matched")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = read(MATCHED / "protocol.local.json")["protocol"]["validation"]
    figure, axes = plt.subplots(len(cases), 6, figsize=(12, 16), squeeze=False)
    rows = []
    for i, case in enumerate(cases, 1):
        earlier, later, _, native, rigid, grid, valid, center, _ = branch.roi(case)
        folder = CACHE / f"case-{i:02}"
        prediction = MATCHED / "preservation" / f"forecast-{i:02}" / "candidate"
        forecast = branch.cached_source(prediction)
        reference = native_points(segment(native, folder / "native")["vessels"], native, rigid, grid, valid)
        old = branch.masks_on(earlier, folder / "Copy-forward fine", grid, valid)["vessels"]
        new = branch.masks_on(forecast, prediction, grid, valid)["vessels"]
        old_d = branch.distances(reference, physical(grid, np.argwhere(skeletonize(old))))
        new_d = branch.distances(reference, physical(grid, np.argwhere(skeletonize(new))))
        select = reference[(np.abs(reference[:, 0] - center[0]) >= 35) & (old_d <= 2) & (new_d > 2)]
        if not len(select):
            rows.append(dict(case=i, eligible_points=0))
            continue
        point = select[np.argsort(select[:, 2], kind="stable")[len(select)//2]]
        x, y, z = grid.TransformPhysicalPointToIndex(tuple(point))
        arrays = [branch.as_array(image) for image in (earlier, forecast, later)]
        for offset, (plane, plane_name) in enumerate(((lambda a: a[z], "axial"), (lambda a: a[:, y], "coronal"))):
            v = y if offset == 0 else z
            for j, (image, title) in enumerate(zip(arrays, ("Copy-forward", "Preservation", "Actual"))):
                ax = axes[i-1, offset*3+j]
                aspect = 1 if offset == 0 else grid.GetSpacing()[2]
                ax.imshow(plane(image), cmap="gray", vmin=-950, vmax=-250, origin="lower", aspect=aspect)
                ax.scatter(x, v, s=100, facecolors="none", edgecolors="#00ffff", linewidths=0.8)
                ax.set(xlim=(x-13, x+13), ylim=(v-13/aspect, v+13/aspect))
                ax.set_title(f"{i} {title} {plane_name}", fontsize=8)
                ax.axis("off")
        rows.append(dict(case=i, eligible_points=len(select), location_zyx=[z,y,x],
                         center_hu=[float(a[z,y,x]) for a in arrays]))
        save(ROOT / "samples.local.json", rows)
    figure.tight_layout(pad=0.45)
    figure.savefig(ROOT / "matched-slices.png", dpi=125)


if __name__ == "__main__":
    main()
