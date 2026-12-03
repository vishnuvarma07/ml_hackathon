"""Train from scratch on fixed-size 3D patches using patient-level splits."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import save, validate
from .model import ResidualUNet, configure, normalize
from .preprocess import PROCESSED


def cases(manifest, split):
    rows = json.loads(Path(manifest).read_text(encoding="utf-8"))
    validate(rows)
    selected = [r for r in rows if r["split"] == split and r["preprocessing_status"] == "ready"]
    if not selected:
        raise ValueError(f"No ready {split} cases")
    return selected


def load_case(case):
    with np.load(case["path"], allow_pickle=False) as data:
        covered = data["covered"]
        return data["hu"], data["later"], covered, np.argwhere(data["lung"] & covered)


def sample(case, patch, rng, device):
    earlier, later, overlap, centers = case
    center = centers[rng.integers(len(centers))]
    starts = np.clip(center - patch // 2, 0, np.maximum(0, np.array(earlier.shape) - patch))
    key = tuple(slice(s, s + patch) for s in starts)
    pad = [(0, max(0, patch - n)) for n in earlier.shape]
    x = np.pad(normalize(earlier[key]), pad)
    y = np.pad(normalize(later[key]), pad)
    covered = np.pad(overlap[key], pad)
    return tuple(torch.from_numpy(arr)[None, None].to(device) for arr in (x, y, covered))


def loss_on(model, batch, device):
    x, y, covered = batch
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        estimate = model(x)
        absolute = (estimate.float() - y).abs()
        return (absolute * covered).sum() / covered.sum().clamp_min(1)


def train(config, manifest, checkpoint, device):
    started = time.perf_counter()
    configure(config["seed"], device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rng = np.random.default_rng(config["seed"])
    train_rows = [load_case(row) for row in cases(manifest, "train")]
    val_rows = [load_case(row) for row in cases(manifest, "val")]
    model = ResidualUNet(config["width"]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best = float("inf")
    history = []
    for step in range(1, config["steps"] + 1):
        model.train()
        batch = sample(train_rows[rng.integers(len(train_rows))], config["patch"], rng, device)
        optim.zero_grad(set_to_none=True)
        loss = loss_on(model, batch, device)
        scaler.scale(loss).backward()
        scaler.step(optim)
        scaler.update()
        if step % config["validation_every"] == 0 or step == config["steps"]:
            model.eval()
            validation_rng = np.random.default_rng(config["seed"] + 1)
            with torch.no_grad():
                score = np.mean([loss_on(model, sample(row, config["patch"], validation_rng, device),
                                         device).item() for row in val_rows for _ in range(4)])
            if not np.isfinite(score):
                raise ValueError("Validation loss is nonfinite")
            if score < best:
                best = score
                best_step = step
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                temp = checkpoint.with_suffix(".tmp")
                torch.save(dict(width=config["width"], patch=config["patch"], state=model.state_dict(), step=step,
                                validation_loss=float(score)), temp)
                temp.replace(checkpoint)
            print(f"step={step} train={loss.item():.5f} val={score:.5f}", flush=True)
            history.append(dict(step=step, train_loss=loss.item(), validation_loss=float(score)))
    run = dict(config=config, train_patients=len(train_rows), val_patients=len(val_rows),
               best_step=best_step, history=history, seconds=time.perf_counter() - started,
               manifest_sha256=hashlib.sha256(Path(manifest).read_bytes()).hexdigest())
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
