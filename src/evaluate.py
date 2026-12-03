"""Evaluate matched full volumes on the fixed held-out patient split."""
import argparse
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import save
from .model import forecast, load_model
from .preprocess import HIGH, LOW, PROCESSED
from .train import cases


def visual(path, earlier, target, baseline, prediction, lung, covered):
    midpoint = int(np.argmax(lung.sum(axis=(1, 2))))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for ax, volume, title in zip(axes.flat, (earlier, target, baseline, prediction),
                                 ("Earlier CT", "Later CT (aligned)", "Copy baseline", "Model")):
        ax.imshow(volume[midpoint], cmap="gray", vmin=-1000, vmax=200, origin="lower")
        ax.set_title(title)
        ax.axis("off")
    for ax, estimate, title in zip(axes.flat[4:], (baseline, prediction),
                                   ("Copy absolute error", "Model absolute error")):
        error = np.ma.masked_where(~covered[midpoint], np.abs(estimate[midpoint] - target[midpoint]))
        image = ax.imshow(error, cmap="magma", vmin=0, vmax=300, origin="lower")
        ax.contour(lung[midpoint], levels=[0.5], colors="cyan", linewidths=0.5)
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(image, ax=list(axes.flat[4:]), label="Absolute error (HU)", shrink=0.7, extend="max")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate(manifest, checkpoint, output, patch, device, exclude_manifest=None, geometry=False):
    output.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint, device) if checkpoint else None
    rows = []
    test_rows = cases(manifest, "test")
    if exclude_manifest:
        excluded = {row["patient_id"] for row in json.loads(exclude_manifest.read_text(encoding="utf-8"))}
        test_rows = [row for row in test_rows if row["patient_id"] not in excluded]
    if not test_rows:
        raise ValueError("No eligible held-out patients")
    for index, case in enumerate(test_rows):
        with np.load(case["path"], allow_pickle=False) as data:
            earlier = data["hu"]
            target = data["later"].clip(LOW, HIGH)
            mask = data["lung"] & data["covered"]
            baseline = earlier.clip(LOW, HIGH)
            if not mask.any():
                raise ValueError("Empty evaluation mask")
            row = {"patient_id": case["patient_id"], "masked_voxels": int(mask.sum())}
            estimates = {"baseline": baseline}
            if model is not None:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                started = time.perf_counter()
                prediction = forecast(model, earlier, patch or model.patch, device)
                row["forecast_seconds"] = time.perf_counter() - started
                row["shape_zyx"] = list(earlier.shape)
                if not np.isfinite(prediction).all():
                    raise ValueError("Invalid forecast")
                if device.type == "cuda":
                    row["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                    row["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
                estimates["model"] = prediction
                visual(output / f"comparison-{index + 1:02}.png", earlier, target, baseline,
                       prediction, mask, data["covered"])
            for name, estimate in estimates.items():
                error = np.abs(estimate - target)
                row[f"{name}_lung_mae_hu"] = float(error[mask].mean())
                row[f"{name}_overlap_mae_hu"] = float(error[data["covered"]].mean())
            if geometry:
                from .preprocess import lung_mask
                from .refine import surface_metrics

                try:
                    actual = lung_mask(target)
                    row["geometry"] = {
                        name: surface_metrics(lung_mask(estimate), actual, data["covered"],
                                              data["spacing_xyz"][::-1])
                        for name, estimate in estimates.items()
                    }
                except ValueError as error:
                    row["geometry_error"] = str(error)
            rows.append(row)
    macro = {key: float(np.mean([row[key] for row in rows]))
             for key in rows[0] if key.endswith("_mae_hu")}
    summary = dict(metrics=macro, patients=rows)
    if geometry:
        complete = [row["geometry"] for row in rows if "geometry" in row]
        summary["geometry_patients"] = len(complete)
        if complete:
            summary["geometry"] = {name: {key: float(np.mean([r[name][key] for r in complete]))
                                          for key in first}
                                   for name, first in complete[0].items()}
    save(output / "metrics.json", summary)
    print(f"Held-out patients: {len(rows)}. See metrics and slices in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/pilot.pt"))
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("reports/pilot"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patch", type=int)
    parser.add_argument("--exclude-manifest", type=Path,
                        help="Exclude patients in a previously inspected cohort")
    parser.add_argument("--geometry", action="store_true", help="Report automatic-mask surface metrics")
    args = parser.parse_args()
    evaluate(args.manifest, None if args.baseline_only else args.checkpoint,
             args.output, args.patch, torch.device(args.device), args.exclude_manifest, args.geometry)
