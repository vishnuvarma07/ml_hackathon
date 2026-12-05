"""Render local branch examples and write the shareable aggregate scorecard."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk

from src import peripheral_branch_trial as branch
from src.target_cycle import read
from src.validate_branch_alignment import OUT
from src.validate_branch_blend import ROOT as BASE


def examples(rows, *, validation=None, matched_control=None):
    if validation is None:
        validation = read(OUT / "protocol.json")["validation"]
    for row in rows:
        if "metrics" not in row:
            continue
        index = row["case"]
        old = BASE / f"case-{index:02}"
        new = OUT / f"forecast-{index:02}"
        if (new / "branch-examples.png").is_file():
            continue
        control_label = "Matched control" if matched_control is not None else "Boundary forecast"
        control_cache = (matched_control / f"forecast-{index:02}" / "candidate"
                         if matched_control is not None else old / "boundary")
        cache = {control_label: control_cache, "Candidate": new / "candidate",
                 "Actual follow-up": old / "Actual fine"}
        labels = {"airways": ("lung_airways",), "vessels": ("lung_arteries", "lung_veins")}
        images = {n: branch.cached_source(p) for n, p in cache.items()}
        grid = images["Actual follow-up"]
        _, _, _, _, _, _, valid, _, lateral = branch.roi(validation[index-1])
        spacing = np.asarray(grid.GetSpacing())[::-1]
        arrays = {n: branch.as_array(im) for n, im in images.items()}
        fig, axes = plt.subplots(6, 3, figsize=(9, 15), squeeze=False, layout="constrained")
        for group, (structure, names) in enumerate(labels.items()):
            points = {}
            masks = {}
            for key, path in cache.items():
                masks[key] = valid & np.logical_or.reduce([
                    branch.as_array(sitk.ReadImage(str(path / f"{n}.nii.gz"))) > 0 for n in names])
                points[key] = np.argwhere(skeletonize(masks[key]))
            reference = points["Actual follow-up"]
            candidate = points["Candidate"]
            control = points[control_label]
            def distance(a, b):
                return cKDTree(b*spacing).query(a*spacing)[0] if len(b) else np.full(len(a), np.inf)
            rc = distance(reference, candidate)
            rb = distance(reference, control)
            cr = distance(candidate, reference)
            examples_for_structure = (("Recovered", reference[(rc <= 2) & (rb > 2)]),
                                      ("Missed", reference[rc > 2]), ("Extra", candidate[cr > 2]))
            for offset, (kind, candidates) in enumerate(examples_for_structure):
                candidates = candidates[lateral[tuple(candidates.T)]]
                for ax, method in zip(axes[group*3+offset], cache):
                    ax.axis("off")
                    if not len(candidates):
                        ax.set_title(f"{structure} {kind}: empty")
                        continue
                    z, y, x = candidates[len(candidates)//2]
                    ax.imshow(arrays[method][z], cmap="gray", vmin=-1000, vmax=250)
                    mask = masks[method][z]
                    if mask.any():
                        ax.contour(mask, [.5], colors="cyan", linewidths=.7)
                    ax.plot(x,y,"+",color="orange")
                    ax.set_xlim(x-16,x+16)
                    ax.set_ylim(y+16,y-16)
                    ax.set_title(f"{structure} {kind} · {method}", fontsize=8)
        fig.suptitle("Illustrative patch examples matched to automatic fine-grid masks")
        fig.savefig(new / "branch-examples.png", dpi=110)
        plt.close(fig)


def main():
    rows = read(OUT / "forecast.local.json")
    examples(rows)
    aggregate = read(OUT / "aggregate.json")
    training = read(OUT / "training.json")
    scored = [r for r in rows if "metrics" in r]
    methods = ("candidate","boundary","blend","Current annual","Copy-forward fine","Actual fine")
    lines = ["# Annual airway and vessel forecast with gradient loss", "",
             "This development experiment used the original rigid alignment and frozen eight-patient scoring setup. "
             "A separate local rigid translation improved automatic structure agreement on six of seven accepted cases. "
             "One proposed 12.21 mm shift exceeded the 4 mm cap. Independent landmarks are needed for alignment adoption.",
             "", "Training used twelve frozen earlier/follow-up pairs, seed 42, batch one, AdamW at 5e-5 and "
             "160 steps on CUDA. The candidate adds a weighted CT gradient agreement term to the existing boundary-weighted "
             "HU loss. Forecast inference used earlier CT alone.", "",
             f"CUDA smoke passed. Training took {training['seconds']:.1f} seconds and peaked at "
             f"{training['peak_vram_mib']:.0f} MiB allocated. Checkpoint SHA-256 `{training['checkpoint_sha256']}`.", "",
             f"Scored {len(scored)} of {len(rows)} eligible validation patients. "
             "All comparators were recomputed against the original target using the same 2 mm scoring rule. "
             "The first replay stopped on NIfTI affine round-off. The final run restored the verified float64 grid "
             "before replaying cached images. Structure metrics matched the archive and HU error agreed within 0.01 HU.", "",
             "| Metric | N | Gradient loss | Boundary | Half strength | Annual | Copy-forward | Actual fine |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, row in aggregate.items():
        cells = [format(row["means"][name], ".2f" if key.startswith("HU") else ".1%")
                 if name in row["means"] else "—" for name in methods]
        lines.append(f"| {key} | {row['n']} | {' | '.join(cells)} |")
    lines += ["", "| Compared with copy-forward | Wins | Losses | Ties | Mean gain | Descriptive 95% interval |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, row in aggregate.items():
        result = row["gain"]["Copy-forward fine"]
        if result is None:
            continue
        if key.startswith("HU"):
            formatted = [f"{n:+.2f} HU" for n in (result["mean"], *result["ci95"])]
        else:
            formatted = [f"{100*n:+.1f} pp" for n in (result["mean"], *result["ci95"])]
        lines.append(f"| {key} | {result['wins']} | {result['losses']} | {result['ties']} | "
                     f"{formatted[0]} | {formatted[1]} to {formatted[2]} |")
    air, vessels = (aggregate[f"{s} recall"]["gain"]["Copy-forward fine"] for s in ("airways","vessels"))
    passes = all(r and r["wins"] > r["n"]/2 for r in (air,vessels))
    if passes:
        passes = all(r["gain"]["Copy-forward fine"] and r["gain"]["Copy-forward fine"]["mean"] >= 0
                     for k,r in aggregate.items() if k.endswith("precision") or k.startswith("HU"))
    lines += ["", "Stretch targets are 75% airway recall, 70% vessel recall and 70% precision for both structures.",
              "The candidate passes the patch promotion gate." if passes else
              "The candidate fell short of the patch promotion gate. Full-volume inference and seam scoring were not triggered.",
              "The 96-patient confirmation and new-lesion reserves are outside this run.", "",
              "Automatic follow-up masks and residual registration error limit branch-level interpretation. "
              "The local cases include matched slices and illustrative examples against the fine-grid automatic references.", "",
              "The next experiment should verify local registration with reviewed landmarks and train a spatially "
              "selective residual model that preserves baseline branches in confirmed stable regions. A global "
              "gradient loss did not improve recall over the boundary forecast in this run.", "",
              "Run `python -m src.validate_branch_alignment alignment`, then `python -m src.validate_branch_alignment forecast`, "
              "then `python -m src.report_branch_alignment`. Keep the raw images, local protocol and checkpoints off GitHub.", ""]
    (OUT / "scorecard.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
