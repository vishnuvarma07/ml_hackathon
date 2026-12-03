"""Fine-tune CT gradients and compare lung boundaries on validation patients only."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

from .data import save
from .mesh import write_mesh
from .model import configure, forecast, load_model
from .preprocess import HIGH, LOW, lung_mask
from .train import cases, load_case, sample


def surface_metrics(prediction, target, overlap, spacing):
    # Exclude the edge of the shared field of view from surface distances.
    interior = ndimage.binary_erosion(overlap, border_value=0)
    p = (prediction & ~ndimage.binary_erosion(prediction)) & interior
    t = (target & ~ndimage.binary_erosion(target)) & interior
    if not p.any() or not t.any():
        raise ValueError("No comparable interior lung surfaces")
    p_to_t = ndimage.distance_transform_edt(~t, sampling=spacing)[p]
    t_to_p = ndimage.distance_transform_edt(~p, sampling=spacing)[t]
    intersection = (prediction & target & overlap).sum()
    return dict(dice=float(2 * intersection / ((prediction & overlap).sum() + (target & overlap).sum())),
                mean_surface_mm=float((p_to_t.mean() + t_to_p.mean()) / 2),
                hd95_mm=float(max(np.quantile(p_to_t, 0.95), np.quantile(t_to_p, 0.95))))


def read_validation(manifest):
    result = []
    for row in cases(manifest, "val"):
        with np.load(row["path"], allow_pickle=False) as data:
            earlier, later, covered = data["hu"], data["later"].clip(LOW, HIGH), data["covered"]
            geometry = tuple(data[key] for key in ("spacing_xyz", "origin_xyz", "direction_xyz"))
            result.append((earlier, later, covered, data["lung"], lung_mask(later), geometry))
    return result


def measure(model, validation, device, directory=None, label="forecast"):
    rows = []
    for index, (earlier, later, coverage, earlier_mask, target, geometry) in enumerate(validation, 1):
        prediction = (forecast(model, earlier, model.patch, device) if model is not None
                      else earlier.clip(LOW, HIGH))
        mask = lung_mask(prediction)
        region = earlier_mask & coverage
        scores = surface_metrics(mask, target, coverage, geometry[0][::-1])
        scores["lung_mae_hu"] = float(np.abs(prediction[region] - later[region]).mean())
        rows.append(scores)
        if directory:
            write_mesh(directory / f"validation-{index}-{label}.ply", mask, *geometry)
            if label == "copy":
                write_mesh(directory / f"validation-{index}-actual.ply", target, *geometry)
    average = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
    return dict(mean=average, patients=rows)


def training_loss(model, batch, objective):
    if objective == "surface":
        earlier, later, covered, boundary = batch
        with torch.autocast("cuda"):
            prediction = model(earlier).float()
        intensity = ((prediction - later).abs() * covered).sum() / covered.sum().clamp_min(1)
        valid = (boundary != 0) & covered
        logits = 25 * ((-400 - LOW) / (HIGH - LOW) - prediction)
        contour = F.binary_cross_entropy_with_logits(logits, (boundary > 0).float(), reduction="none")
        return intensity + 0.02 * (contour * valid).sum() / valid.sum().clamp_min(1)
    earlier, later, covered = batch
    with torch.autocast("cuda"):
        error = model(earlier).float() - later
        intensity = (error.abs() * covered).sum() / covered.sum().clamp_min(1)
        gradients = []
        for axis in (-3, -2, -1):
            left = covered.narrow(axis, 0, covered.size(axis) - 1)
            right = covered.narrow(axis, 1, covered.size(axis) - 1)
            pair = left & right
            gradients.append((error.diff(dim=axis).abs() * pair).sum() / pair.sum().clamp_min(1))
    return intensity + 0.25 * torch.stack(gradients).mean()


def run(manifest, checkpoint, output, objective):
    device = torch.device("cuda")
    configure(42, device)
    output.mkdir(parents=True, exist_ok=True)
    validation = read_validation(manifest)
    training = [load_case(row) for row in cases(manifest, "train")]
    boundaries = [None] * len(training)
    if objective == "surface":
        for index, (_, later, _, _) in enumerate(training):
            mask = lung_mask(later.clip(LOW, HIGH))
            band = ndimage.binary_dilation(mask) & ~ndimage.binary_erosion(mask)
            boundaries[index] = np.where(band, np.where(mask, 1, -1), 0).astype(np.int8)
    rng = np.random.default_rng(42)
    model = load_model(checkpoint, device)
    reference = measure(model, validation, device)
    results = dict(objective=objective, copy=measure(None, validation, device, output, "copy"),
                   starting_checkpoint=reference, history=[])
    print("Starting validation:", reference["mean"], flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00005)
    scaler = torch.amp.GradScaler("cuda")
    selected = None
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, 501):
        model.train()
        index = rng.integers(len(training))
        batch = sample(training[index], model.patch, rng, device, boundaries[index])
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(training_loss(model, batch, objective)).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 125:
            continue
        scores = measure(model.eval(), validation, device)
        results["history"].append(dict(step=step, **scores))
        mean = scores["mean"]
        print(step, mean, flush=True)
        # Require a geometry improvement and preserve the average overlap and image MAE.
        initial = reference["mean"]
        if (mean["mean_surface_mm"] < initial["mean_surface_mm"]
                and mean["dice"] >= initial["dice"]
                and mean["lung_mae_hu"] <= initial["lung_mae_hu"]
                and (selected is None or mean["mean_surface_mm"] < selected["mean_surface_mm"])):
            selected = dict(step=step, **mean)
            torch.save(dict(width=model.first[0].out_channels, patch=model.patch,
                            state=model.state_dict(), step=step), output / "boundary.pt")
    winner = load_model(output / "boundary.pt", device) if selected else load_model(checkpoint, device)
    results["selected"] = selected
    results["exported"] = measure(winner, validation, device, output)
    results["elapsed_seconds"] = time.perf_counter() - started
    results["peak_training_and_validation_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    save(output / "metrics.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--objective", choices=("gradient", "surface"), default="gradient")
    args = parser.parse_args()
    run(args.manifest, args.checkpoint, args.output, args.objective)
