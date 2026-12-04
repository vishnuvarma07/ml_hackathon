"""Run a small native-resolution forecast experiment for known baseline nodules."""
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from src.audit_nlstx import links, native_box
from src.evaluate_nodule_detector import image_on_grid
from src.model import ResidualUNet, configure, forecast, load_model, normalize
from src.nodule_alignment import refine
from src.preprocess import HIGH, LOW, load_series


SIZE = (48,)*3
STEP_COUNT = 120
DEVICE = torch.device("cuda")


def resample(image, origin, transform, default=LOW, interpolator=sitk.sitkLinear):
    return sitk.GetArrayFromImage(sitk.Resample(
        image, SIZE, transform, interpolator, tuple(origin), (1.,)*3,
        tuple(np.eye(3).ravel()), float(default), sitk.sitkFloat32))


def prepare(case, annotations, prior):
    t0, span, _ = native_box(case["scans"][0], annotations[0])
    origin = t0 - 23.5
    path = Path(case["path"])
    rigid = sitk.ReadTransform(str(path.with_suffix(".h5")))
    identity = sitk.Transform(3, sitk.sitkIdentity)
    with np.load(path, allow_pickle=False) as data:
        spacing = data["spacing_xyz"]
        direction = data["direction_xyz"]
        center = (np.linalg.solve(direction, t0-data["origin_xyz"])/spacing)[::-1]
        shift = refine(data["hu"], data["later"], data["covered"], center,
                       spacing[::-1], max(12., span/2+5))
        translation = sitk.TranslationTransform(3, tuple(direction@shift[::-1]))
        target_transform = sitk.CompositeTransform([rigid, translation])
        coverage = resample(image_on_grid(data["covered"], data), origin, translation,
                            default=0., interpolator=sitk.sitkNearestNeighbor) > 0
        if coverage.mean() < .98:
            raise ValueError("Insufficient follow-up coverage")
        old = None
        if case["split"] == "val":
            old_volume = forecast(prior, data["hu"], prior.patch, DEVICE)
            old = normalize(resample(image_on_grid(old_volume, data), origin, identity))
    scans = [load_series(Path("data/raw")/row["series_id"], row["series_id"], case["patient_id"], expected=row)
             for row in case["scans"]]
    if any(i < 0 or i >= n for corner in (origin, origin+47)
           for i,n in zip(scans[0].TransformPhysicalPointToContinuousIndex(tuple(corner)), scans[0].GetSize())):
        raise ValueError("Baseline crop extends outside the original CT")
    x = normalize(resample(scans[0], origin, identity))
    y = normalize(resample(scans[1], origin, target_transform))
    return x, y, coverage, old


def main():
    configure(42, DEVICE)
    rng = np.random.default_rng(42)
    prior = load_model(Path("models/cohort150.pt"), DEVICE)
    manifest = json.loads(Path("data/manifests/cohort1000-processed.json").read_text())
    source = [r for r in manifest if r["split"] in {"train", "val"} and r["preprocessing_status"]=="ready"]
    cohorts = {"train": [], "val": []}
    exclusions = {"train": 0, "val": 0}
    for case, annotations in links(source):
        try:
            cohorts[case["split"]].append(prepare(case, annotations, prior))
        except (RuntimeError, ValueError):
            exclusions[case["split"]] += 1
        print(f"Prepared train={len(cohorts['train'])} val={len(cohorts['val'])} excluded={exclusions}", flush=True)
    if not all(cohorts.values()):
        raise ValueError("Training and validation both require native-resolution patches")
    model = ResidualUNet(8).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    radius = np.linalg.norm(np.indices(SIZE)-23.5, axis=0)
    region = radius <= 10
    weights = torch.as_tensor(np.where(region, 4., 1.), device=DEVICE, dtype=torch.float32)
    for step in range(STEP_COUNT):
        x,y,coverage,_ = cohorts["train"][rng.integers(len(cohorts["train"]))]
        x,y,coverage = (torch.as_tensor(a, device=DEVICE)[None,None] for a in (x,y,coverage))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        loss = ((pred.float()-y).abs()*weights*coverage).sum()/(weights*coverage).sum()
        loss.backward()
        optimizer.step()
        if (step+1)%30 == 0:
            print(f"Step {step+1}/{STEP_COUNT} loss {loss.item():.4f}", flush=True)
    records = []
    model.eval()
    with torch.inference_mode():
        for x,y,coverage,old in cohorts["val"]:
            pred = model(torch.as_tensor(x, device=DEVICE)[None,None])[0,0].cpu().numpy().clip(0,1)
            mask = coverage & region
            records.append({name: float(np.abs(a[mask]-y[mask]).mean()*(HIGH-LOW))
                            for name,a in (("copy",x),("cohort150",old),("patch",pred))})
    metrics = dict(train=len(cohorts["train"]), validation=len(records), exclusions=exclusions,
                   region_mae_hu={k: float(np.mean([r[k] for r in records])) for k in records[0]},
                   peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20, 1))
    torch.save(dict(width=8, patch=48, spacing_mm=1, state=model.state_dict()),
               "models/nlstx-patch-pilot.pt")
    Path("reports/nlstx-audit/patch-pilot.json").write_text(
        json.dumps(metrics | {"validation_pairs": records}, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
