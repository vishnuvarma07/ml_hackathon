"""Train from scratch on fixed-size 3D patches using patient-level splits."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import save, validate
from .model import ResidualUNet, configure, forecast, load_model, normalize
from .preprocess import HIGH, LOW, PROCESSED


def cases(manifest, split):
    rows = json.loads(Path(manifest).read_text(encoding="utf-8"))
    validate(rows)
    selected = [r for r in rows if r["split"] == split and r["preprocessing_status"] == "ready"]
    if not selected:
        raise ValueError(f"No ready {split} cases")
    return selected


def load_case(case, cache_dir=None):
    if cache_dir is not None:
        return map_case(case, cache_dir)
    with np.load(case["path"], allow_pickle=False) as data:
        covered = data["covered"]
        return data["hu"], data["later"], covered, np.argwhere(data["lung"] & covered)


def map_case(case, cache_dir):
    series = case["scans"][0]["series_id"]
    folder = cache_dir / series
    folder.mkdir(parents=True, exist_ok=True)
    keys = ("hu", "later", "covered", "centers")
    paths = [folder / (key + ".npy") for key in keys]
    if not all(path.is_file() for path in paths):
        with np.load(case["path"], allow_pickle=False) as data:
            covered = data["covered"]
            arrays = (data["hu"], data["later"], covered, np.flatnonzero(data["lung"] & covered))
            for path, array in zip(paths, arrays):
                temporary = path.with_suffix(".tmp.npy")
                np.save(temporary, array, allow_pickle=False)
                temporary.replace(path)
    return tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in paths)


def sample(case, patch, rng, device, boundary=None):
    earlier, later, overlap, centers = case
    center = centers[rng.integers(len(centers))]
    if centers.ndim == 1:
        center = np.asarray(np.unravel_index(center, earlier.shape))
    starts = np.clip(center - patch // 2, 0, np.maximum(0, np.array(earlier.shape) - patch))
    key = tuple(slice(s, s + patch) for s in starts)
    pad = [(0, max(0, patch - n)) for n in earlier.shape]
    x = np.pad(normalize(earlier[key]), pad)
    y = np.pad(normalize(later[key]), pad)
    covered = np.pad(overlap[key], pad)
    arrays = (x, y, covered)
    if boundary is not None:
        arrays += (np.pad(boundary[key], pad),)
    return tuple(torch.from_numpy(arr)[None, None].to(device) for arr in arrays)


def loss_on(model, batch, device):
    x, y, covered = batch
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        estimate = model(x)
        absolute = (estimate.float() - y).abs()
        return (absolute * covered).sum() / covered.sum().clamp_min(1)


def full_validation(rows, model, patch, device):
    scores = []
    for row in rows:
        with np.load(row["path"], allow_pickle=False) as data:
            region = data["lung"] & data["covered"]
            forecast_hu = forecast(model, data["hu"], patch, device)
            scores.append(np.abs(forecast_hu[region] - data["later"][region].clip(LOW, HIGH)).mean())
    return float(np.mean(scores)) / (HIGH - LOW)


def save_checkpoint(path, model, config, step, score):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(dict(width=config["width"], patch=config["patch"], state=model.state_dict(),
                    step=step, validation_loss=float(score)), temporary)
    temporary.replace(path)


def train(config, manifest, checkpoint, device):
    started = time.perf_counter()
    configure(config["seed"], device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rng = np.random.default_rng(config["seed"])
    manifest_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    cache = (Path("data/processed/training-cache") / manifest_hash
             if config.get("disk_cache", False) else None)
    train_rows = [load_case(row, cache) for row in cases(manifest, "train")]
    val_rows = cases(manifest, "val")
    eligible_validation = len(val_rows)
    if "validation_limit" in config:
        val_rows = sorted(val_rows, key=lambda row: hashlib.sha256(
            f'{config["seed"]}:{row["patient_id"]}'.encode()).digest())[:config["validation_limit"]]
    full_volume = config.get("full_volume_validation", False)
    val_cache = [] if full_volume else [load_case(row) for row in val_rows]
    warm_start = config.get("warm_start")
    if warm_start:
        model = load_model(warm_start, device)
        if not full_volume or model.patch != config["patch"] or model.first[0].out_channels != config["width"]:
            raise ValueError("Warm start requires full-volume validation and matching patch/model sizes")
    else:
        model = ResidualUNet(config["width"]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optim, config["steps"],
                 eta_min=config["minimum_learning_rate"]) if "minimum_learning_rate" in config else None)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best = float("inf")
    history = []
    if warm_start:
        best = full_validation(val_rows, model, config["patch"], device)
        if not np.isfinite(best):
            raise ValueError("Warm-start validation loss is nonfinite")
        best_step = 0
        history.append(dict(step=0, validation_loss=best))
        save_checkpoint(checkpoint, model, config, best_step, best)
        print(f"Starting checkpoint validation lung MAE={best * (HIGH - LOW):.2f} HU", flush=True)
    for step in range(1, config["steps"] + 1):
        model.train()
        batch = sample(train_rows[rng.integers(len(train_rows))], config["patch"], rng, device)
        optim.zero_grad(set_to_none=True)
        loss = loss_on(model, batch, device)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        if scheduler:
            scheduler.step()
        if step % 250 == 0:
            print(f"train step {step}/{config['steps']}", flush=True)
        if step % config["validation_every"] == 0 or step == config["steps"]:
            model.eval()
            if full_volume:
                score = full_validation(val_rows, model, config["patch"], device)
                print(f"step={step} full-volume validation lung MAE={score * (HIGH - LOW):.2f} HU", flush=True)
            else:
                validation_rng = np.random.default_rng(config["seed"] + 1)
                with torch.no_grad():
                    score = np.mean([loss_on(model, sample(row, config["patch"], validation_rng, device),
                                             device).item() for row in val_cache for _ in range(4)])
            if not np.isfinite(score):
                raise ValueError("Validation loss is nonfinite")
            if score < best:
                best = score
                best_step = step
                save_checkpoint(checkpoint, model, config, best_step, best)
            print(f"step={step} train={loss.item():.5f} val={score:.5f}", flush=True)
            history.append(dict(step=step, train_loss=loss.item(), validation_loss=float(score)))
            save(checkpoint.with_suffix(".progress.json"),
                 dict(best_step=best_step, config=config, history=history))
    run = dict(config=config, train_patients=len(train_rows), val_patients=len(val_rows),
               eligible_validation_patients=eligible_validation,
               best_step=best_step, history=history, seconds=time.perf_counter() - started,
               manifest_sha256=manifest_hash)
    if device.type == "cuda":
        run.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    save(checkpoint.with_suffix(".json"), run)
    print(f"Training completed in {run['seconds']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--manifest", type=Path, default=PROCESSED)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/pilot.pt"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(json.loads(args.config.read_text()), args.manifest, args.checkpoint, torch.device(args.device))
