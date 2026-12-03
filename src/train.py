"""Train from scratch on fixed-size 3D patches using patient-level splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import validate
from .model import ResidualUNet, configure, normalize
from .preprocess import PROCESSED


def cases(manifest, split):
    rows = json.loads(Path(manifest).read_text(encoding="utf-8"))
    validate(rows)
    selected = [r for r in rows if r["split"] == split and r["preprocessing_status"] == "ready"]
    if not selected:
        raise ValueError(f"No ready {split} cases")
    return selected


def sample(case, patch, rng, device):
    with np.load(case["path"], allow_pickle=False) as data:
        lung = data["lung"]
        center = np.argwhere(lung)[rng.integers(lung.sum())]
        starts = np.clip(center - patch // 2, 0, np.maximum(0, np.array(lung.shape) - patch))
        key = tuple(slice(s, s + patch) for s in starts)
        pad = [(0, max(0, patch - n)) for n in lung.shape]
        x = np.pad(normalize(data["hu"][key]), pad)
        y = np.pad(normalize(data["later"][key]), pad)
        covered = np.pad(data["covered"][key], pad)
    return tuple(torch.from_numpy(arr)[None, None].to(device) for arr in (x, y, covered))


def loss_on(model, batch, device):
    x, y, covered = batch
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        estimate = model(x)
        absolute = (estimate.float() - y).abs()
        return (absolute * covered).sum() / covered.sum().clamp_min(1)


def train(config, manifest, checkpoint, device):
    configure(config["seed"], device)
    rng = np.random.default_rng(config["seed"])
    train_rows = cases(manifest, "train")
    val_rows = cases(manifest, "val")
    model = ResidualUNet(config["width"]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best = float("inf")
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
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                temp = checkpoint.with_suffix(".tmp")
                torch.save(dict(width=config["width"], state=model.state_dict(), step=step,
                                validation_loss=float(score)), temp)
                temp.replace(checkpoint)
            print(f"step={step} train={loss.item():.5f} val={score:.5f}", flush=True)
    if device.type == "cuda":
        print(f"CUDA peak allocated MiB: {torch.cuda.max_memory_allocated(device) / 2**20:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.json"))
    parser.add_argument("--manifest", type=Path, default=PROCESSED)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/pilot.pt"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    train(json.loads(args.config.read_text()), args.manifest, args.checkpoint, torch.device(args.device))
