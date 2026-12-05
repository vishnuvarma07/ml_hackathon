"""Save per-patient automatic fork proposals and an aggregate trial scorecard."""
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk

from src import peripheral_branch_trial as branch
from src.measure_internal_anatomy import physical
from src.selective_branch_trial import OUT
from src.target_cycle import read, save
from src.validate_branch_blend import ROOT as BASE


def forks():
    results = []
    protocol = read(OUT / "protocol.json")
    for i, case in enumerate(protocol["validation"], 1):
        earlier, actual, _, _, _, grid, valid, _, lateral = branch.roi(case)
        folder = BASE / f"case-{i:02}"
        a = branch.masks_on(earlier, folder / "Copy-forward fine", grid, valid)
        b = branch.masks_on(actual, folder / "Actual fine", grid, valid)
        proposals = {}
        for name in a:
            points = []
            for mask in (a[name], b[name]):
                centerline = skeletonize(mask)
                indices = np.argwhere(centerline & (convolve(centerline.astype(np.uint8), np.ones((3,3,3), dtype=np.uint8)) >= 4))
                points.append((physical(grid, indices), lateral[tuple(indices.T)]))
            (left, periphery), (right, _) = points
            proposals[name] = []
            if len(left) and len(right):
                dist, nearest = cKDTree(right).query(left)
                reverse = cKDTree(left).query(right)[1]
                stable = (reverse[nearest] == np.arange(len(left))) & (dist <= 6)
                for region in (False, True):
                    eligible = np.flatnonzero(stable & (periphery == region))
                    for k in eligible[np.argsort(dist[eligible])[:8]]:
                        proposals[name].append(dict(earlier_lps=left[k].tolist(), later_aligned_lps=right[nearest[k]].tolist(),
                                                    distance_mm=float(dist[k]), lateral=region))
        results.append(dict(case=i, proposals=proposals, reviewed=False,
                            view=str(folder / "comparison.png"), alignment_view=f"reports/branch-alignment/alignment-{i:02}/original.png"))
        save(OUT / "fork-proposals.local.json", results)


def scorecard():
    qc = [read(p) for p in sorted(OUT.glob("train-*/qc.json"))]
    training = read(OUT / "training.json")
    data = read(OUT / "aggregate.json")
    cases = read(OUT / "forecast.local.json")
    airrc = [read(p) for p in sorted((OUT / "airrc").glob("case-*/result.json"))]
    methods = ("candidate","boundary","blend","Current annual","Copy-forward fine")
    lines = ["# Annual selective branch preservation trial", "",
             "Learn2Reg publishes manual NLST registration landmarks. Exact series linkage to this trial "
             "was unverified. Automatic fork proposals and matched local views are available for review. "
             "The original rigid alignment was used for every forecast comparison. The prior capped translation "
             "improved both automatic structure distances on six of seven accepted cases.", "",
             f"Training mask checks accepted {sum(r['eligible'] for r in qc)} of {len(qc)} annual pairs. "
             f"{sum(r['eligible'] for r in qc[12:])} of the six new pairs passed. "
             f"{sum(r['annotation_change_links'] for r in qc if r['eligible'])} verified training nodule regions "
             "met the coverage and 2 mm box-span change criterion. Exact-series linked nodule annotations were "
             f"available for {read(OUT / 'annotation-audit.json')['validation_exact_links']} validation regions. "
             "Actual change preservation requires independently annotated validation regions.", "",
             "The loss added 0.5 times baseline CT error inside automatically matched stable branch voxels to "
             "the existing boundary-weighted HU forecast loss. Forecast inference used only the earlier CT. "
             "The expanded training roster also differs from the boundary checkpoint's roster.", "",
             f"CUDA smoke passed. Training took {training['seconds']:.1f} seconds over {training['steps']} steps "
             f"and used {training['peak_vram_mib']:.0f} MiB peak allocation. Checkpoint SHA-256 "
             f"`{training['checkpoint_sha256']}`.", "",
             f"Scored {sum('metrics' in row for row in cases)} of {len(cases)} annual validation patients.", "",
             "| Metric | N | Candidate | Boundary | Half strength | Annual | Copy-forward | Wins/losses vs copy | Paired 95% interval |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in data.items():
        hu = name.startswith("HU")
        scores = " | ".join(format(row["means"][m], ".2f" if hu else ".1%") if m in row["means"] else "—" for m in methods)
        g = row["gain"]["Copy-forward fine"]
        record = f"{g['wins']}/{g['losses']}" if g else "—"
        interval = " to ".join(f"{v:+.2f} HU" if hu else f"{100*v:+.1f} pp" for v in g["ci95"]) if g else "—"
        lines.append(f"| {name} | {row['n']} | {scores} | {record} | {interval} |")
    lines.extend(["", "Stretch goals are 75% airway recall, 70% vessel recall and 70% precision for each.",
                  "Full-volume evaluation requires credible change-region evidence and consistent gains across patients. "
                  "The checkpoint is experimental.", "", f"AirRC reference comparison scored {len(airrc)} recorded scans."])
    for name in ("airways", "vessels"):
        if airrc:
            mean = lambda k: np.mean([r["results"][name][k] for r in airrc if r["results"][name][k] is not None])
            lines.append(f"- {name.title()} lateral recall {mean('lateral_recall'):.1%}, "
                         f"lateral precision {mean('lateral_precision'):.1%}, Dice {mean('dice'):.1%}.")
    lines.extend(["", "Run `python -m src.selective_branch_trial`, `python -m src.score_airrc_expansion`, "
                  "and `python -m src.report_selective_branch` from the repository root.", ""])
    (OUT / "scorecard.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import sys
    forks() if "--forks" in sys.argv else scorecard()
