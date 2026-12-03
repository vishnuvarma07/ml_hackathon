"""Evaluate matched full volumes on the fixed held-out patient split."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import save
from .model import forecast, load_model
from .preprocess import HIGH, LOW, PROCESSED
from .train import cases


def visual(path, arrays, lung):
    midpoint = int(np.argmax(lung.sum(axis=(1, 2))))
    fig, axes = plt.subplots(1, 4, figsize=(13, 4), layout="constrained")
    for ax, volume, title in zip(axes, arrays, ("Earlier CT", "Later CT (aligned)", "Copy baseline", "Model")):
        ax.imshow(volume[midpoint], cmap="gray", vmin=-1000, vmax=200, origin="lower")
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate(manifest, checkpoint, output, patch, device):
    output.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint, device)
    rows = []
    for index, case in enumerate(cases(manifest, "test")):
        with np.load(case["path"], allow_pickle=False) as data:
            earlier = data["hu"]
            target = data["later"].clip(LOW, HIGH)
            mask = data["lung"] & data["covered"]
            baseline = earlier.clip(LOW, HIGH)
            prediction = forecast(model, earlier, patch, device)
            if not mask.any() or not np.isfinite(prediction).all():
                raise ValueError("Invalid evaluation mask or forecast")
            row = {"patient_id": case["patient_id"], "masked_voxels": int(mask.sum())}
            for name, estimate in (("baseline", baseline), ("model", prediction)):
                error = np.abs(estimate - target)
                row[f"{name}_lung_mae_hu"] = float(error[mask].mean())
                row[f"{name}_overlap_mae_hu"] = float(error[data["covered"]].mean())
            visual(output / f"comparison-{index + 1:02}.png", (earlier, target, baseline, prediction), mask)
            rows.append(row)
    macro = {key: float(np.mean([row[key] for row in rows]))
             for key in rows[0] if key.endswith("_mae_hu")}
    save(output / "metrics.json", dict(metrics=macro, patients=rows))
    print(f"Held-out patients: {len(rows)}. See metrics and slices in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/pilot.pt"))
    parser.add_argument("--output", type=Path, default=Path("reports/pilot"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--patch", type=int, default=48)
    args = parser.parse_args()
    evaluate(args.manifest, args.checkpoint, args.output, args.patch, torch.device(args.device))
