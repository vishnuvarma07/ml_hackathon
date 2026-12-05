"""Evaluate a fixed annual blend on fresh development validation patients."""
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import SimpleITK as sitk
import torch

from src import anatomy_resolution_trial as resolution
from src import peripheral_branch_trial as branch
from src.measure_internal_anatomy import native_points, segment
from src.model import configure, forecast, load_model
from src.target_cycle import paired, read, save


ROOT = Path("reports/next-validation/branches")
METHODS = ("Copy-forward fine", "Current annual", "boundary", "blend")
SEED = 42
COUNT = 8


def freeze():
    path = ROOT / "protocol.json"
    prior = read(branch.OUT / "protocol.json")
    excluded = {str(c["patient_id"]) for key in ("train", "validation") for c in prior[key]}
    excluded.update(str(c["patient_id"]) for c in read(resolution.OLD / "protocol.json")["cases"])
    for manifest in Path("data/manifests").glob("*.json"):
        rows = read(manifest)
        if isinstance(rows, list):
            excluded.update(str(c["patient_id"]) for c in rows if isinstance(c, dict) and "patient_id" in c
                            and (c.get("split") == "test"
                                 or manifest.stem.startswith(("nlstx-confirmation", "published-nodule", "tcia-incident"))))
    candidates = [c for c in read(resolution.MANIFEST)
                  if c["split"] == "val" and c["preprocessing_status"] == "ready"
                  and str(c["patient_id"]) not in excluded and Path(c["path"]).is_file()
                  and Path(c["path"]).with_suffix(".h5").is_file()
                  and all((Path("data/raw") / s["series_id"]).is_dir() for s in c["scans"])]
    rows = sorted(candidates, key=lambda c: sha256(f"branch-blend:{SEED}:{c['patient_id']}".encode()).digest())[:COUNT]
    if len(rows) != COUNT or len({c["patient_id"] for c in rows}) != COUNT:
        raise ValueError("Insufficient distinct validation patients")
    checkpoint = branch.OUT / "boundary/checkpoint.pt"
    config = dict(cases=rows, seed=SEED, fraction=0.5, checkpoint=str(checkpoint),
                  checkpoint_sha256=branch.digest(checkpoint), current_sha256=branch.digest(resolution.PRIOR),
                  segmenter_weights={str(p): branch.digest(p) for p in
                                     sorted(Path("models/totalsegmentator").rglob("checkpoint_final.pth"))},
                  reference="Native follow-up automatic masks; shared fine-grid coverage; within 2 mm",
                  region="Physical left-right distance of at least 35 mm from baseline crop center",
                  exclusions="Previously used branch patients, smoke patients and all known reserves",
                  crop="Baseline lung centroid using the original fine-grid trial geometry")
    if config["checkpoint_sha256"] != read(checkpoint.with_name("training.json"))["sha256"]:
        raise ValueError("Boundary model hash mismatch")
    if path.exists() and read(path) != config:
        raise ValueError("Existing protocol differs from the current configuration")
    save(path, config)
    return config


def blend(earlier, predicted):
    if (earlier.GetSize() != predicted.GetSize()
            or earlier.GetSpacing() != predicted.GetSpacing()
            or earlier.GetOrigin() != predicted.GetOrigin()
            or earlier.GetDirection() != predicted.GetDirection()):
        raise ValueError("Forecast geometry differs from baseline geometry")
    a, b = (torch.as_tensor(branch.as_array(im), dtype=torch.float32, device=resolution.DEVICE)
            for im in (earlier, predicted))
    mixed = torch.lerp(a, b, 0.5).cpu().numpy()
    result = sitk.GetImageFromArray(mixed)
    result.CopyInformation(earlier)
    if not np.isfinite(mixed).all() or not np.array_equal(branch.as_array(result), mixed):
        raise ValueError("Float HU failed round-trip check")
    return result


def evaluate(case, folder, boundary, current):
    earlier, target, _, native, rigid, grid, valid, center, lateral = branch.roi(case)
    _, _, _, _, native_baseline_hu, geometry = resolution.framework(case)
    current_hu = forecast(current, native_baseline_hu, current.patch, resolution.DEVICE)
    annual = resolution.resample(resolution.image(current_hu, geometry), grid)
    predicted = resolution.prediction(boundary, earlier)
    volumes = dict(zip(METHODS, (earlier, annual, predicted, blend(earlier, predicted))))
    volumes["Actual fine"] = target
    references = {name: native_points(mask, native, rigid, grid, valid)
                  for name, mask in segment(native, folder / "native").items()}
    masks = {name: branch.masks_on(im, folder / name, grid, valid) for name, im in volumes.items()}
    scores = {name: branch.score(im, masks[name], target, masks["Actual fine"], references,
                                 grid, valid, center, lateral) for name, im in volumes.items()}
    branch.overlays(folder / "comparison.png", volumes, masks, grid,
                    {"lateral airway": lateral, "lateral vessels": lateral}, masks["Actual fine"], "Fresh development validation")
    return scores


def summarize(rows):
    results = {}
    for structure, names in (("airways", ("recall", "precision", "dice")),
                             ("vessels", ("recall", "precision", "dice")), ("HU", ("mae_hu",))):
        for metric in names:
            def value(row, method):
                scores = row["metrics"][method]
                return scores["overall"][metric] if structure == "HU" else scores["peripheral"][structure][metric]
            common = [r for r in rows if "metrics" in r and all(value(r, method) is not None for method in METHODS)]
            arrays = {method: np.array([value(r, method) for r in common]) for method in METHODS}
            gain_direction = -1 if structure == "HU" else 1
            results[f"{structure} {metric}"] = dict(
                paired_patients=len(common),
                means={method: float(a.mean()) for method, a in arrays.items() if len(a)},
                blend_gain={method: paired(gain_direction * (arrays["blend"] - a))
                            for method, a in arrays.items() if method != "blend"},
            )
    return results


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = freeze()
    configure(SEED, resolution.DEVICE)
    test = sitk.GetImageFromArray(np.array([[[-900.5]]], dtype=np.float32))
    assert branch.as_array(blend(test, test)).item() == -900.5
    print("Float HU and CUDA smoke passed", flush=True)
    boundary = load_model(Path(protocol["checkpoint"]), resolution.DEVICE)
    current = load_model(resolution.PRIOR, resolution.DEVICE)
    result_path = ROOT / "patients.local.json"
    rows = read(result_path) if result_path.exists() else []
    for index, case in enumerate(protocol["cases"], 1):
        if any(row["case"] == index for row in rows):
            continue
        started = monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = dict(case=index)
        try:
            row["metrics"] = evaluate(case, ROOT / f"case-{index:02}", boundary, current)
        except (ValueError, OSError, RuntimeError) as error:
            row["exclusion"] = str(error)
        row.update(seconds=monotonic()-started, gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        rows.append(row)
        save(result_path, rows)
        save(ROOT / "aggregate.json", summarize(rows))
        print(f"Case {index}/{COUNT}: {'excluded' if 'exclusion' in row else 'scored'}", flush=True)
        if index == 1 and "exclusion" in row:
            raise RuntimeError(row["exclusion"])


if __name__ == "__main__":
    main()
