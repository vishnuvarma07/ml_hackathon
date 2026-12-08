from pathlib import Path
import numpy as np
from scipy import ndimage

from .volumes import VolumeError, read_npz

WEIGHTS = tuple(f"caliper-supervised_span-fold{i}.local.pt" for i in range(1, 6))

def available(model_dir: Path | None) -> bool:
    return model_dir is not None and all((model_dir / name).is_file() for name in WEIGHTS)

def segment_point(ct: Path, key: str, point, model_dir: Path):
    import torch
    from torch import nn

    volume = read_npz(ct, key)
    spacing = np.asarray(volume.spacing_xyz)[::-1]
    center = (np.linalg.solve(volume.direction_xyz, np.asarray(point) - volume.origin_xyz)
              / volume.spacing_xyz)[::-1]
    axis = np.arange(32) - 15.5
    margins = 16 / spacing
    if not np.isfinite(center).all() or np.any(center - margins < 0) or np.any(center + margins > np.array(volume.data.shape) - 1):
        raise VolumeError("No reliable contour: the selected point lacks a fully covered CT crop.")
    grid = np.meshgrid(*[c + axis / s for c, s in zip(center, spacing)], indexing="ij")
    crop = ndimage.map_coordinates(volume.data.astype(np.float32, copy=False), grid, order=1)
    radius = np.sqrt(sum(a**2 for a in np.ogrid[-15.5:16.5,-15.5:16.5,-15.5:16.5])) / 16
    features = np.stack((np.clip((crop + 1000) / 1400, 0, 1), radius)).astype(np.float32)
    x = torch.from_numpy(features[None])
    predictions = []
    with torch.inference_mode():
        for name in WEIGHTS:
            net = nn.Sequential(nn.Conv3d(2,8,3,padding=1), nn.ReLU(),
                                nn.Conv3d(8,8,3,padding=1), nn.ReLU(), nn.Conv3d(8,1,1)).eval()
            net.load_state_dict(torch.load(model_dir / name, map_location="cpu", weights_only=True))
            predictions.append(net(x).sigmoid().numpy()[0, 0])
    ids, _ = ndimage.label(np.mean(predictions, axis=0) >= .50)
    near = ids[14:18, 14:18, 14:18]
    labels, counts = np.unique(near[near > 0], return_counts=True)
    if not len(labels):
        raise VolumeError("No reliable contour: the model did not find a connected outline at this point.")
    mask = ids == labels[counts.argmax()]
    if any(np.take(mask, [0,-1], axis=i).any() for i in range(3)):
        raise VolumeError("No reliable contour: the outline reaches the crop edge.")
    span = np.ptp(np.argwhere(mask), axis=0) + 1
    if max(span[1:]) < 3 or max(span[1:]) > 10:
        raise VolumeError("No reliable contour: predicted width is outside the experimental 3–10 mm range.")
    native_axes = [np.arange(int(np.ceil(c-m)), int(np.floor(c+m))+1) for c,m in zip(center,margins)]
    native_grid = np.meshgrid(*[15.5+(a-c)*s for a,c,s in zip(native_axes,center,spacing)], indexing="ij")
    sampled = ndimage.map_coordinates(mask.astype(np.uint8),native_grid,order=0).astype(bool)
    if np.count_nonzero(sampled) < 4:
        raise VolumeError("No reliable contour: too few acquired voxels support a 3D surface.")
    native_mask = np.zeros(volume.data.shape, dtype=bool)
    native_mask[np.ix_(*native_axes)] = sampled
    return native_mask, volume
