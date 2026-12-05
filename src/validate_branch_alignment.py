"""Annual rigid alignment review and gradient-loss forecast trial."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk
import torch

from src import anatomy_resolution_trial as resolution
from src import peripheral_branch_trial as branch
from src.measure_internal_anatomy import native_points, physical, segment
from src.model import configure, load_model
from src.preprocess import write_qc
from src.target_cycle import paired, read, save
from src.validate_branch_blend import ROOT as BASE, METHODS as CONTROLS


OUT = Path("reports/branch-alignment")
SEED = resolution.SEED
STEPS = resolution.STEPS
MAX_SHIFT = 4.0
GRADIENT_WEIGHT = 0.5
CHECKPOINT = OUT / "checkpoint.pt"


def freeze():
    trial = read(branch.OUT / "protocol.json")
    baseline = read(BASE / "protocol.json")
    if any(branch.digest(Path(path)) != digest for path, digest in baseline["segmenter_weights"].items()):
        raise ValueError("Frozen segmenter weights changed")
    for key, path in (("checkpoint_sha256", Path(baseline["checkpoint"])),
                      ("current_sha256", resolution.PRIOR)):
        if branch.digest(path) != baseline[key]:
            raise ValueError("Frozen baseline checkpoint changed")
    tests = set()
    for path in Path("data/manifests").glob("*.json"):
        rows = read(path)
        if isinstance(rows, list):
            tests.update(str(row["patient_id"]) for row in rows if isinstance(row, dict) and "patient_id" in row
                         and (row.get("split") == "test" or path.stem.startswith(
                             ("nlstx-confirmation", "published-nodule", "tcia-incident"))))
    patients = [str(c["patient_id"]) for c in trial["train"] + baseline["cases"]]
    scans = [scan["series_id"] for c in trial["train"] + baseline["cases"] for scan in c["scans"]]
    if len(set(patients)) != len(patients) or set(patients) & tests or len(scans) != len(set(scans)):
        raise ValueError("Overlapping trial patients or series")
    protocol = dict(train=trial["train"], validation=baseline["cases"], seed=SEED, steps=STEPS,
                    starting_sha256=branch.digest(resolution.PRIOR), history=baseline,
                    training_arrays=[read(branch.OUT / "training-cases" / f"{i:02}" / "qc.json")
                                     for i in range(1, len(trial["train"])+1)],
                    excluded_test_ids=len(tests), optimizer="AdamW lr 5e-5, batch 1, CUDA bfloat16",
                    loss="Frozen boundary-weighted HU L1 plus 0.5 times masked adjacent-voxel gradient L1 per mm",
                    alignment="Fine-grid cropped mutual information, residual rigid translation capped at 4 mm",
                    alignment_gate=("Report structure agreement on common coverage with both automatic masks. "
                                    "Independent landmarks are required for changing the forecast target frame."),
                    promotion="Both recalls above copy-forward on a majority, mean precision and HU MAE no worse than copy-forward")
    path = OUT / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Protocol drift")
    save(path, protocol)
    return protocol


def refine(earlier, actual, valid):
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(32)
    registration.SetMetricFixedMask(branch.image_on(valid, earlier))
    registration.SetMetricMovingMask(branch.image_on(valid, actual))
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsRegularStepGradientDescent(0.5, 0.01, 40)
    registration.SetInitialTransform(sitk.TranslationTransform(3))
    transform = registration.Execute(earlier, actual)
    displacement = np.linalg.norm(transform.TransformPoint((0., 0., 0.)))
    return transform, float(displacement)


def agreement(first, second, grid, valid):
    a, b = (physical(grid, np.argwhere(skeletonize(mask & valid))) for mask in (first, second))
    if not len(a) or not len(b):
        return None
    forward = cKDTree(a).query(b)[0]
    reverse = cKDTree(b).query(a)[0]
    return dict(recall_2mm=float((forward <= 2).mean()), precision_2mm=float((reverse <= 2).mean()),
                symmetric_mean_mm=float((forward.mean()+reverse.mean()) / 2))


def alignment_case(index, case):
    earlier, actual, _, native, rigid, grid, valid, _, _ = branch.roi(case)
    cached = BASE / f"case-{index:02}"
    first = branch.masks_on(earlier, cached / "Copy-forward fine", grid, valid)
    second = branch.masks_on(actual, cached / "Actual fine", grid, valid)
    folder = OUT / f"alignment-{index:02}"
    folder.mkdir(exist_ok=True)
    write_qc(folder / "original.png", branch.as_array(earlier), branch.as_array(actual), valid)
    result = dict(case=index, earlier_spacing_xyz=resolution.series(case, 0).GetSpacing(),
                  later_spacing_xyz=native.GetSpacing(), patch_spacing_xyz=grid.GetSpacing(),
                  original_valid_voxels=int(valid.sum()), crop_voxels=int(valid.size),
                  original_rigid_parameters=list(rigid.GetParameters()))
    try:
        shift, length = refine(earlier, actual, valid)
    except RuntimeError as error:
        return result | {"exclusion": str(error)}
    result.update(shift_mm=length, pull_displacement_xyz_mm=shift.TransformPoint((0., 0., 0.)))
    if not np.isfinite(length) or length > MAX_SHIFT:
        return result | {"exclusion": "Residual translation exceeded the frozen 4 mm cap"}
    common = valid & branch.on_grid(valid, grid, grid, shift)
    if common.sum() < 1000:
        return result | {"exclusion": "Insufficient intersection coverage"}
    composite = sitk.CompositeTransform([rigid, shift])
    moved = resolution.clip(resolution.resample(native, grid, composite))
    write_qc(folder / "refined.png", branch.as_array(earlier), branch.as_array(moved), common)
    result["intersection_voxels"] = int(common.sum())
    result["structure"] = {}
    for name in first:
        transferred = branch.on_grid(second[name], grid, grid, shift)
        result["structure"][name] = dict(original=agreement(first[name], second[name], grid, common),
                                         refined=agreement(first[name], transferred, grid, common))
    error = lambda im: float(np.abs(branch.as_array(earlier)[common]-branch.as_array(im)[common]).mean())
    result["hu_mae"] = dict(original=error(actual), refined=error(moved))
    return result


def alignment(protocol):
    path = OUT / "alignment.local.json"
    rows = read(path) if path.exists() else []
    order = [4, 1, 2, 3, 5, 6, 7, 8]
    for index in order:
        if any(row["case"] == index for row in rows):
            continue
        rows.append(alignment_case(index, protocol["validation"][index-1]))
        save(path, rows)
        print(f"Alignment case {index}: {'excluded' if 'exclusion' in rows[-1] else 'scored'}", flush=True)


def train(protocol):
    path = OUT / "training.json"
    if path.exists():
        if branch.digest(CHECKPOINT) != read(path)["checkpoint_sha256"]:
            raise ValueError("Saved checkpoint hash mismatch")
        return load_model(CHECKPOINT, resolution.DEVICE)
    configure(SEED, resolution.DEVICE)
    rows = branch.training_data(protocol, float("inf"))
    for i, metadata in enumerate(protocol["training_arrays"], 1):
        source = branch.OUT / "training-cases" / f"{i:02}" / "paired.npz"
        if branch.digest(source) != metadata["training_arrays_sha256"]:
            raise ValueError("Cached training arrays differ from the frozen protocol")
    started = monotonic()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(resolution.PRIOR, resolution.DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    rng = np.random.default_rng(SEED)

    def loss(index):
        x, y, mask, weight = [torch.from_numpy(a)[None,None].to(resolution.DEVICE) for a in rows[index]]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            estimate = model(x).float()
        error = estimate-y
        hu = (error.abs()*weight).sum()/weight.sum()
        spacing = protocol["training_arrays"][index]["spacing_xyz"]
        gradients = []
        for axis, mm in zip((-1,-2,-3), spacing):
            edge = mask.narrow(axis, 0, mask.size(axis)-1) * mask.narrow(axis, 1, mask.size(axis)-1)
            gradients.append((torch.diff(error, dim=axis).abs()*edge).sum() / edge.sum().clamp_min(1) / mm)
        value = hu + GRADIENT_WEIGHT * torch.stack(gradients).mean()
        if not torch.isfinite(value):
            raise ValueError("Training loss is nonfinite")
        return value

    smoke = loss(0)
    smoke.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("Smoke gradients are nonfinite")
    smoke_value = float(smoke.detach())
    del smoke
    print("CUDA forward/backward smoke passed", flush=True)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        value = loss(int(rng.integers(len(rows))))
        value.backward()
        optimizer.step()
    temporary = CHECKPOINT.with_suffix(".tmp")
    torch.save(dict(width=model.first[0].out_channels, patch=64, state=model.state_dict()), temporary)
    temporary.replace(CHECKPOINT)
    save(path, dict(checkpoint_sha256=branch.digest(CHECKPOINT), seconds=monotonic()-started,
                    peak_vram_mib=torch.cuda.max_memory_allocated()/2**20, smoke_loss=smoke_value,
                    final_loss=float(value.detach()), steps=STEPS, seed=SEED))
    print("Gradient loss training finished", flush=True)
    return model.eval()


def evaluate(protocol, model):
    path = OUT / "forecast.local.json"
    rows = read(path) if path.exists() else []
    archive = {r["case"]: r["metrics"] for r in read(BASE / "patients.local.json")}
    for i, case in enumerate(protocol["validation"], 1):
        if any(row["case"] == i for row in rows):
            continue
        started = monotonic()
        torch.cuda.reset_peak_memory_stats()
        row = {"case": i}
        try:
            earlier, target, _, native, rigid, grid, valid, center, lateral = branch.roi(case)
            cached = BASE / f"case-{i:02}"
            predicted = resolution.prediction(model, earlier)
            reference = {name: native_points(mask, native, rigid, grid, valid)
                         for name, mask in segment(native, cached / "native").items()}
            folder = OUT / f"forecast-{i:02}"
            volumes = {"Copy-forward fine": earlier}
            for name in CONTROLS[1:]:
                image = branch.cached_source(cached / name)
                for actual_geometry, expected in ((image.GetOrigin(), grid.GetOrigin()),
                                                  (image.GetSpacing(), grid.GetSpacing()),
                                                  (image.GetDirection(), grid.GetDirection())):
                    if not np.allclose(actual_geometry, expected, atol=1e-4, rtol=0):
                        raise ValueError(f"Frozen geometry drift: {name}")
                # The NIfTI affine rounds away the original grid's float64 precision.
                image.CopyInformation(grid)
                volumes[name] = image
            volumes.update(candidate=predicted)
            volumes["Actual fine"] = target
            masks = {name: branch.masks_on(im, (cached / name if name != "candidate" else folder / name),
                                           grid, valid) for name, im in volumes.items()}
            scores = {name: branch.score(im, masks[name], target, masks["Actual fine"], reference,
                                         grid, valid, center, lateral) for name, im in volumes.items()}
            for name in CONTROLS:
                for region, observed in scores[name].items():
                    expected = archive[i][name][region]
                    hu_match = (observed["mae_hu"] == expected["mae_hu"]
                                or observed["mae_hu"] is not None and expected["mae_hu"] is not None
                                and abs(observed["mae_hu"]-expected["mae_hu"]) < 0.01)
                    if not hu_match or any(observed[s] != expected[s] for s in branch.STRUCTURES):
                        raise ValueError(f"Frozen comparator drift: {name} in {region}. "
                                         f"Observed {observed}, expected {expected}")
            row["metrics"] = scores
            branch.overlays(folder / "comparison.png", volumes, masks, grid,
                            {"lateral airway": lateral, "lateral vessels": lateral},
                            masks["Actual fine"], "Annual gradient-loss evaluation")
        except (ValueError, OSError, RuntimeError) as error:
            row.pop("metrics", None)
            row["exclusion"] = str(error)
        row.update(seconds=monotonic()-started, peak_vram_mib=torch.cuda.max_memory_allocated()/2**20)
        rows.append(row)
        save(path, rows)
        print(f"Forecast case {i}: {'excluded' if 'exclusion' in row else 'scored'}", flush=True)
        if "exclusion" in row and "drift" in row["exclusion"]:
            raise ValueError(row["exclusion"])


def summarize():
    rows = [r for r in read(OUT / "forecast.local.json") if "metrics" in r]
    summary = {}
    for structure, metrics in (("airways", ("recall", "precision", "dice")),
                               ("vessels", ("recall", "precision", "dice")), ("HU", ("mae_hu",))):
        for metric in metrics:
            methods = (*CONTROLS, "candidate", "Actual fine")
            def value(row, name):
                score = row["metrics"][name]
                return score["overall"][metric] if structure == "HU" else score["peripheral"][structure][metric]
            common = [r for r in rows if all(value(r,n) is not None for n in methods)]
            values = {n: np.array([value(r,n) for r in common]) for n in methods}
            direction = -1 if structure == "HU" else 1
            summary[f"{structure} {metric}"] = dict(n=len(common),
                means={n: float(v.mean()) for n,v in values.items() if len(v)},
                gain={n: paired(direction*(values["candidate"]-values[n])) for n in CONTROLS})
    save(OUT / "aggregate.json", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("alignment","forecast"))
    phase = parser.parse_args().phase
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = freeze()
    if phase == "alignment":
        alignment(protocol)
    else:
        if len(read(OUT / "alignment.local.json")) != len(protocol["validation"]):
            raise ValueError("Finish the alignment review before training")
        evaluate(protocol, train(protocol))
        summarize()


if __name__ == "__main__":
    main()
