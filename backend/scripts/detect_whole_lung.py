"""Whole-volume baseline nodule candidate pilot using the frozen MONAI detector."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import SimpleITK as sitk
import torch

from src.evaluate_nodule_detector import CROP, SPACING, RAS_TO_LPS, image_on_grid, load_detector, SHA256

THRESHOLD = 0.20
STRIDE = (80, 80, 48)
MERGE_MM = 5.0


def starts(n, width, stride):
    last = max(0, n - width)
    return sorted({*range(0, last + 1, stride), last})


@torch.inference_mode()
def search(path):
    device = torch.device("cuda")
    detector = load_detector(device)
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    with np.load(path, allow_pickle=False) as data:
        image = image_on_grid(data["hu"], data)
    if not np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-4):
        raise ValueError("Pilot expects an axis-aligned LPS baseline CT")
    size = np.ceil((np.asarray(image.GetSize()) - 1) * image.GetSpacing() / SPACING).astype(int) + 1
    if np.prod(size) > 160_000_000:
        raise ValueError("Detector grid exceeds pilot size limit")
    origin = image.TransformIndexToPhysicalPoint((image.GetWidth()-1, image.GetHeight()-1, 0))
    grid = sitk.Resample(image, size.tolist(), sitk.Transform(), sitk.sitkLinear, origin,
                         SPACING.tolist(), RAS_TO_LPS.ravel().tolist(), -1024, sitk.sitkFloat32)
    scaled = np.ascontiguousarray(np.clip((sitk.GetArrayViewFromImage(grid).transpose(2,1,0)+1024)/1324,0,1))
    rows = []
    count = 0
    for start in itertools.product(*(starts(n, width, stride) for n,width,stride in zip(size,CROP,STRIDE))):
        patch = scaled[tuple(slice(i,i+w) for i,w in zip(start,CROP))]
        patch = np.pad(patch, [(0,w-n) for n,w in zip(patch.shape,CROP)])
        result = detector([torch.from_numpy(patch[None]).to(device)])[0]
        for box,score in zip(result["box"].cpu().numpy(),result["label_scores"].cpu().numpy()):
            if score < THRESHOLD:
                continue
            center = (box[:3]+box[3:])/2+np.asarray(start)
            if np.any(center < 0) or np.any(center > size-1):
                continue
            point = grid.TransformContinuousIndexToPhysicalPoint(tuple(center.astype(float)))
            index = image.TransformPhysicalPointToContinuousIndex(point)
            if any(i < -0.5 or i > n-0.5 for i,n in zip(index,image.GetSize())):
                continue
            rows.append({"score":float(score),"xyz_mm":list(point),
                         "extent_mm":((box[3:]-box[:3])*SPACING).tolist()})
        count += 1
    kept = []
    for candidate in sorted(rows,key=lambda row:row["score"],reverse=True):
        if any(np.linalg.norm(np.subtract(candidate["xyz_mm"],prior["xyz_mm"])) < MERGE_MM
               for prior in kept):
            continue
        kept.append(candidate)
    return {"status":"complete", "tiles":count, "input_size_xyz":image.GetSize(),
            "grid_size_xyz":size.tolist(),"threshold":THRESHOLD,"merge_mm":MERGE_MM,
            "checkpoint_sha256":SHA256,"before_dedup":len(rows),"candidates":kept,
            "seconds":round(time.perf_counter()-start_time,2),
            "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,1)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    result=search(args.baseline)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2),encoding="utf-8")
    temp.replace(args.output)
    print({key:value for key,value in result.items() if key!="candidates"},flush=True)
    print("Candidates:",len(result["candidates"]),flush=True)
