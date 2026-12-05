"""Train and replay a baseline-only residual model with branch preservation."""
from pathlib import Path
from time import monotonic

import numpy as np
from scipy import ndimage
import torch

from src import validate_branch_alignment as trial
from src import report_branch_alignment as report
from src import peripheral_branch_trial as branch
from src import anatomy_resolution_trial as resolution
from src.audit_nlstx import links, native_box
from src.model import configure, load_model, normalize
from src.target_cycle import read, save

OUT = Path("reports/selective-branch")
NEW = Path("data/manifests/nlstx-anatomy-expansion-processed.json")
WEIGHT = 0.5


def prepare(protocol):
    training = protocol["train"]
    validation = protocol["validation"]
    annotated = {}
    for case, pair in links(training + validation):
        annotated.setdefault(case["patient_id"], []).append(pair)
    validation_regions = sum(len(annotated.get(c["patient_id"], [])) for c in validation)
    save(OUT / "annotation-audit.json", dict(validation_exact_links=validation_regions))
    for i, case in enumerate(training, 1):
        folder = OUT / f"train-{i:02}"
        folder.mkdir(exist_ok=True)
        if (folder / "qc.json").exists():
            if (folder / "arrays.npz").exists() or not read(folder / "qc.json")["eligible"]:
                continue
        earlier, target, _, _, rigid, grid, valid, _, lateral = branch.roi(case)
        first = branch.masks_on(earlier, folder / "earlier", grid, valid)
        second = branch.masks_on(target, folder / "later", grid, valid)
        spacing = np.array(grid.GetSpacing())[::-1]
        exclusion = np.zeros(valid.shape, dtype=bool)
        shape = np.indices(valid.shape, sparse=True)
        change = np.zeros_like(exclusion)
        links_in_patch = 0
        for pair in annotated.get(case["patient_id"], []):
            try:
                one, two = [native_box(scan, ann)[:2] for scan, ann in zip(case["scans"], pair)]
            except (ValueError, RuntimeError, OSError):
                continue
            later = rigid.GetInverse().TransformPoint(tuple(two[0]))
            if np.linalg.norm(one[0]-later) > 8:
                continue
            regions = []
            for center, diameter in ((one[0], one[1]), (later, two[1])):
                index = grid.TransformPhysicalPointToContinuousIndex(tuple(center))[::-1]
                regions.append(sum(((x-k)*mm)**2 for x,k,mm in zip(shape,index,spacing)) <= (diameter/2+3)**2)
            local = (regions[0] | regions[1]) & valid
            if not local.any():
                continue
            exclusion |= local
            if abs(one[1]-two[1]) >= 2:
                links_in_patch += 1
                change |= local
        observed, actual = map(branch.as_array, (earlier, target))
        stable = np.zeros_like(exclusion)
        bands = np.zeros_like(exclusion)
        counts = {}
        for name, mask in first.items():
            other = second[name]
            if other.any():
                close = ndimage.distance_transform_edt(~other, sampling=spacing) <= 2
                consistent = mask & close & valid & (np.abs(observed-actual) <= 100) & ~exclusion
                stable |= consistent
                counts[name] = int(consistent.sum())
                bands |= (ndimage.distance_transform_edt(~other, sampling=spacing)
                          + ndimage.distance_transform_edt(other, sampling=spacing) <= branch.BAND_MM)
            else:
                counts[name] = 0
        eligible = all(count >= 8 for count in counts.values())
        branch.overlays(folder / "qc.png", {"Earlier":earlier,"Actual":target},
                        {"Earlier":first,"Actual":second},grid,
                        {"lateral airway":lateral,"lateral vessels":lateral},second,
                        "Training masks before stability filtering")
        qc = dict(case=i, eligible=eligible, stable_voxels=counts,
                  valid_voxels=int(valid.sum()), annotation_change_links=links_in_patch,
                  annotation_change_voxels=int(change.sum()), origin_xyz=grid.GetOrigin(),
                  spacing_xyz=grid.GetSpacing(), direction=grid.GetDirection())
        if eligible:
            path = folder / "arrays.npz"
            np.savez_compressed(path, earlier=normalize(observed), target=normalize(actual), stable=stable,
                                weighted=valid.astype(np.float32)*np.where(bands, branch.WEIGHT, 1).astype(np.float32))
            qc["sha256"] = branch.digest(path)
        save(folder / "qc.json", qc)
        print(f"Training masks {i}/{len(training)}: {'ready' if eligible else 'excluded'}", flush=True)


def fit(protocol, *, output=OUT, cache=OUT, preservation_weight=WEIGHT):
    path = output / "checkpoint.pt"
    stats = output / "training.json"
    if stats.exists():
        if branch.digest(path) != read(stats)["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed on resume")
        return load_model(path, resolution.DEVICE)
    rows = []
    for i in range(1, len(protocol["train"])+1):
        folder = cache / f"train-{i:02}"
        qc = read(folder / "qc.json")
        if qc["eligible"]:
            source = folder / "arrays.npz"
            if branch.digest(source) != qc["sha256"]:
                raise ValueError("Training arrays changed")
            with np.load(source, allow_pickle=False) as data:
                rows.append(tuple(data[k] for k in ("earlier","target","stable","weighted")))
    configure(trial.SEED, resolution.DEVICE)
    torch.cuda.reset_peak_memory_stats()
    started = monotonic()
    model = load_model(resolution.PRIOR, resolution.DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    rng = np.random.default_rng(trial.SEED)
    def loss(row):
        x, y, stable, weight = [torch.from_numpy(a)[None,None].to(resolution.DEVICE) for a in row]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x).float()
        hu = ((pred-y).abs()*weight).sum()/weight.sum()
        if preservation_weight == 0:
            return hu
        return hu + preservation_weight*((pred-x).abs()*stable).sum()/stable.sum()
    smoke = loss(rows[0])
    smoke.backward()
    if not torch.isfinite(smoke) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("Invalid CUDA smoke test")
    print("CUDA forward/backward passed", flush=True)
    for _ in range(trial.STEPS):
        opt.zero_grad(set_to_none=True)
        value = loss(rows[rng.integers(len(rows))])
        if not torch.isfinite(value):
            raise ValueError("Nonfinite training loss")
        value.backward()
        opt.step()
    temporary = path.with_suffix(".tmp")
    torch.save(dict(width=model.first[0].out_channels, patch=64, state=model.state_dict()), temporary)
    temporary.replace(path)
    save(stats, dict(checkpoint_sha256=branch.digest(path), seconds=monotonic()-started, steps=trial.STEPS,
                     peak_vram_mib=torch.cuda.max_memory_allocated()/2**20, training_cases=len(rows),
                     smoke_loss=float(smoke.detach()), final_loss=float(value.detach())))
    print("Selective residual training finished", flush=True)
    return model.eval()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prior = read(trial.OUT / "protocol.json")
    protocol = dict(train=prior["train"] + [c for c in read(NEW) if c["split"]=="train" and c["preprocessing_status"]=="ready"],
                    validation=prior["validation"], seed=trial.SEED, steps=trial.STEPS, weight=WEIGHT,
                    start_sha256=branch.digest(resolution.PRIOR), alignment="original frozen rigid",
                    rules="2 mm corresponding masks, 100 HU agreement, annotated nodule neighborhoods exempt, minimum eight voxels per structure",
                    source_protocol_sha256=branch.digest(trial.OUT / "protocol.json"))
    reserved = set()
    reserved_series = set()
    for p in NEW.parent.glob("*.json"):
        rows = read(p)
        if isinstance(rows, list):
            for c in rows:
                if isinstance(c, dict) and "patient_id" in c and (
                    c.get("split")=="test" or p.stem.startswith(("nlstx-confirmation","tcia-incident","published-nodule"))
                ):
                    reserved.add(str(c["patient_id"]))
                    reserved_series.update(s["series_id"] for s in c.get("scans", []))
    patients = [str(c["patient_id"]) for c in protocol["train"]+protocol["validation"]]
    series = [s["series_id"] for c in protocol["train"]+protocol["validation"] for s in c["scans"]]
    if len(set(patients)) != len(patients) or set(patients)&reserved or len(set(series))!=len(series) or set(series)&reserved_series:
        raise ValueError("Overlapping split or reserve")
    if protocol["start_sha256"] != prior["starting_sha256"]:
        raise ValueError("Starting checkpoint differs")
    path = OUT / "protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Frozen protocol drift")
    save(path, protocol)
    prepare(protocol)
    model = fit(protocol)
    trial.OUT = OUT
    trial.evaluate(protocol, model)
    trial.summarize()
    report.OUT = OUT
    report.examples(read(OUT / "forecast.local.json"))


if __name__ == "__main__":
    main()
