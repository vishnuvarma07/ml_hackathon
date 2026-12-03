"""Patch-based residual forecast in the earlier CT coordinate frame."""
import argparse
import itertools
import os
import time

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from .preprocess import HIGH, LOW, lung_mask


def normalize(hu):
    return np.clip((hu - LOW) / (HIGH - LOW), 0, 1).astype(np.float32)


def block(inputs, outputs):
    return nn.Sequential(nn.Conv3d(inputs, outputs, 3, padding=1), nn.GroupNorm(4, outputs),
                         nn.SiLU(), nn.Conv3d(outputs, outputs, 3, padding=1),
                         nn.GroupNorm(4, outputs), nn.SiLU())


class ResidualUNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = block(1, width)
        self.down_first = nn.Conv3d(width, width, 2, stride=2)
        self.second = block(width, width * 2)
        self.down_second = nn.Conv3d(width * 2, width * 2, 2, stride=2)
        self.bottom = block(width * 2, width * 4)
        self.expand_second = nn.ConvTranspose3d(width * 4, width * 4, 2, stride=2)
        self.up_second = block(width * 6, width * 2)
        self.expand_first = nn.ConvTranspose3d(width * 2, width * 2, 2, stride=2)
        self.up_first = block(width * 3, width)
        self.output = nn.Conv3d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        a = self.first(x)
        b = self.second(self.down_first(a))
        c = self.bottom(self.down_second(b))
        d = self.up_second(torch.cat((self.expand_second(c), b), dim=1))
        e = self.up_first(torch.cat((self.expand_first(d), a), dim=1))
        return x + self.output(e)


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ResidualUNet(checkpoint["width"])
    model.load_state_dict(checkpoint["state"])
    model.patch = checkpoint.get("patch", 48)
    return model.to(device).eval()


@torch.inference_mode()
def forecast(model, hu, patch, device):
    volume = normalize(hu)
    shape = volume.shape
    volume = np.pad(volume, [(0, max(0, patch - n)) for n in shape])
    starts = []
    for n in volume.shape:
        last = n - patch
        starts.append(sorted(set(range(0, last + 1, patch // 2)) | {last}))
    taper = np.maximum(np.hanning(patch), 0.05).astype(np.float32)
    weight = taper[:, None, None] * taper[None, :, None] * taper[None, None, :]
    output = np.zeros_like(volume)
    weights = np.zeros_like(volume)
    for start in itertools.product(*starts):
        key = tuple(slice(s, s + patch) for s in start)
        x = torch.from_numpy(volume[key].copy())[None, None].to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            estimate = model(x)
        output[key] += estimate[0, 0].float().cpu().numpy() * weight
        weights[key] += weight
    result = (output / weights)[tuple(slice(0, n) for n in shape)]
    return result.clip(0, 1) * (HIGH - LOW) + LOW


def blend_boundary(earlier, prediction, spacing_xyz, width_mm):
    mask = lung_mask(earlier)
    surface = mask & ~ndimage.binary_erosion(mask)
    distance = ndimage.distance_transform_edt(~surface, sampling=spacing_xyz[::-1])
    amount = np.minimum(distance / width_mm, 1).astype(np.float32)
    baseline = earlier.clip(LOW, HIGH)
    return baseline + amount * (prediction - baseline)


def infer(source, output, checkpoint, mock, device, boundary_mm=None):
    started = time.perf_counter()
    with np.load(source, allow_pickle=False) as case:
        fields = {key: case[key] for key in ("hu", "spacing_xyz", "origin_xyz", "direction_xyz")}
    hu = fields["hu"]
    if (hu.ndim != 3 or not hu.size or hu.size > 30_000_000 or not np.isfinite(hu).all()
            or fields["spacing_xyz"].shape != (3,) or not np.allclose(fields["spacing_xyz"], 2)
            or fields["origin_xyz"].shape != (3,) or not np.isfinite(fields["origin_xyz"]).all()
            or fields["direction_xyz"].shape != (3, 3)
            or not np.allclose(fields["direction_xyz"].T @ fields["direction_xyz"], np.eye(3), atol=1e-4)):
        raise ValueError("Invalid input array or physical geometry")
    if mock:
        fields["hu"] = hu.clip(LOW, HIGH).astype(np.float32)
    else:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model = load_model(checkpoint, device)
        fields["hu"] = forecast(model, hu, model.patch, device)
        if boundary_mm is not None:
            fields["hu"] = blend_boundary(hu, fields["hu"], fields["spacing_xyz"], boundary_mm)
    np.savez_compressed(output, **fields)
    print(f"{'mock' if mock else 'model'} inference and write: {time.perf_counter() - started:.2f}s")
    if not mock and device.type == "cuda":
        print(f"CUDA peak allocated/reserved MiB: {torch.cuda.max_memory_allocated(device) / 2**20:.1f}"
              f" / {torch.cuda.max_memory_reserved(device) / 2**20:.1f}")


def configure(seed, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if device.type == "cpu":
        torch.set_num_threads(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint")
    mode.add_argument("--mock", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--boundary-mm", type=float,
                        help="Experimental width for retaining T0 detail near the lung surface")
    args = parser.parse_args()
    if args.boundary_mm is not None and (args.mock or not np.isfinite(args.boundary_mm) or args.boundary_mm <= 0):
        parser.error("--boundary-mm requires a checkpoint and a finite positive width")
    infer(args.source, args.output, args.checkpoint, args.mock, torch.device(args.device),
          args.boundary_mm)
