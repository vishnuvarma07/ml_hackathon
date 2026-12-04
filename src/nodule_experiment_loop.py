"""Bounded validation experiments on matched native nodule patches."""
import copy
import json
from pathlib import Path
import time

import numpy as np
import SimpleITK as sitk
import torch

from src.audit_nlstx import links, native_box
from src.evaluate_nodule_detector import load_detector, match
from src.model import ResidualUNet, configure, load_model
from src.nodule_alignment import refine
from src.preprocess import HIGH, LOW
from src.train_nodule_patch import DEVICE, SIZE, prepare

SEED = 42
STEPS = 120
REGION = np.linalg.norm(np.indices(SIZE)-23.5, axis=0) <= 10
PRIOR = Path("models/cohort150.pt")


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def validation(model, rows):
    scores, predictions = [], []
    model.eval()
    with torch.inference_mode():
        for pid, (x,y,covered,old), _ in rows:
            p = model(torch.from_numpy(x)[None,None].to(DEVICE))[0,0].cpu().numpy().clip(0,1)
            predictions.append(p)
            mask = covered & REGION
            scores.append(dict(patient_id=pid, **{
                name: float(np.abs(a[mask]-y[mask]).mean()*(HIGH-LOW))
                for name,a in (("copy",x),("cohort150",old),("patch",p))}))
    means = {k: float(np.mean([r[k] for r in scores])) for k in ("copy","cohort150","patch")}
    return means, scores, predictions


def train(config, train_rows, val_rows, output, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Four-hour budget reached")
    output.mkdir()
    write(output/"config.json", config)
    configure(config["seed"], DEVICE)
    rng = np.random.default_rng(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    model = ResidualUNet(config["width"]).to(DEVICE)
    if config["warm"]:
        model.load_state_dict(torch.load(PRIOR, weights_only=True, map_location="cpu")["state"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    weights = torch.from_numpy(np.where(REGION, config["weight"], 1.).astype(np.float32)).to(DEVICE)
    for step in range(config["steps"]):
        if time.monotonic() >= deadline:
            raise TimeoutError("Four-hour budget reached")
        _, (x,y,covered,_), _ = train_rows[rng.integers(len(train_rows))]
        x,y,covered = (torch.from_numpy(a)[None,None].to(DEVICE) for a in (x,y,covered))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x).float()
        loss = ((pred-y).abs()*weights*covered).sum()/(weights*covered).sum()
        if config["edge"]:
            errors = []
            for axis in (2,3,4):
                adjacent = covered.narrow(axis, 0, 47) & covered.narrow(axis, 1, 47)
                errors.append(((pred.diff(dim=axis)-y.diff(dim=axis)).abs()*adjacent).sum()
                              / adjacent.sum().clamp_min(1))
            loss += config["edge"]*sum(errors)/3
        if step == 0 and not torch.isfinite(loss):
            raise ValueError("Nonfinite loss in the smoke step")
        loss.backward()
        optimizer.step()
    means, details, predictions = validation(model, val_rows)
    path = output/"checkpoint.pt"
    torch.save(dict(width=config["width"], patch=48, spacing_mm=1, state=model.state_dict()), path)
    result = dict(config=config, region_mae_hu=means, validation_patients=len(details), patient_scores=details,
                  wins_ties_losses={k: [sum(op(r["patch"],r[k]) for r in details)
                                       for op in (float.__lt__,float.__eq__,float.__gt__)]
                                    for k in ("copy","cohort150")},
                  runtime_seconds=round(time.monotonic()-started,2),
                  peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                  checkpoint=str(path))
    write(output/"metrics.json", result)
    print(json.dumps({k:v for k,v in result.items() if k!="patient_scores"}), flush=True)
    return result, predictions


def detector_check(rows, predictions):
    detector = load_detector(DEVICE)
    counts = dict(copy=0, cohort150=0, patch=0, actual=0)
    eligible = 0
    for (_, (x,y,covered,old), (case, annotations)), pred in zip(rows, predictions):
        t0, span, _ = native_box(case["scans"][0], annotations[0])
        t1, _, _ = native_box(case["scans"][1], annotations[1])
        path = Path(case["path"])
        with np.load(path, allow_pickle=False) as data:
            spacing, direction = data["spacing_xyz"], data["direction_xyz"]
            center = (np.linalg.solve(direction, t0-data["origin_xyz"])/spacing)[::-1]
            shift = refine(data["hu"],data["later"],data["covered"],center,spacing[::-1],max(12.,span/2+5))
        rigid = sitk.ReadTransform(str(path.with_suffix(".h5"))).GetInverse()
        target = np.asarray(rigid.TransformPoint(tuple(t1))) - direction@shift[::-1]
        if np.linalg.norm(target-t0)>8:
            continue
        eligible += 1
        for key,a in (("copy",x),("cohort150",old),("patch",pred),("actual",y)):
            im = sitk.GetImageFromArray(a*(HIGH-LOW)+LOW)
            im.SetOrigin(tuple(t0-23.5))
            hit = match(detector, im, t0, DEVICE)
            counts[key] += int(hit is not None and np.linalg.norm(np.asarray(hit["center_lps"])-target)<=8)
    return dict(eligible=eligible, matched=counts, missed={k:eligible-v for k,v in counts.items()})


def main():
    deadline = time.monotonic()+4*3600
    out = Path("reports/nodule-experiment-loop")
    out.mkdir(exist_ok=True)
    directory = Path("data/manifests")
    manifest = json.loads((directory/"cohort1000-processed.json").read_text())
    held = {str(r["patient_id"]) for r in manifest if r["split"]=="test"}
    for name in ("published-nodule-reserve","published-nodule-external","nlstx-linked-pilot",
                 "cohort150-processed","cohort84-processed","cohort60-processed","expanded-processed","processed"):
        rows = json.loads((directory/f"{name}.json").read_text())
        held.update(str(r["patient_id"]) for r in rows
                    if r["split"]=="test" or name.startswith(("published-","nlstx-")))
    candidates = links([r for r in manifest if r["split"] in {"train","val"} and r["preprocessing_status"]=="ready"])
    cohorts = {"train": [], "val": []}
    ids = [str(r["patient_id"]) for r,_ in candidates]
    if len(set(ids))!=len(ids) or set(ids)&held:
        raise ValueError("Duplicate individuals or overlap with held-out patients")
    write(out/"frozen-split.json", {split: [r for r,_ in candidates if r["split"]==split] for split in cohorts})
    prior = load_model(PRIOR, DEVICE)
    for case, annotations in candidates:
        cohorts[case["split"]].append((str(case["patient_id"]), prepare(case,annotations,prior), (case,annotations)))
        print(f"Prepared {len(cohorts['train'])} train and {len(cohorts['val'])} validation", flush=True)
    train_rows, val_rows = cohorts["train"], cohorts["val"]
    loaded = load_model(Path("models/nlstx-patch-pilot.pt"),DEVICE)
    reproduced, details, old_predictions = validation(loaded,val_rows)
    reference = json.loads(Path("reports/nlstx-audit/patch-pilot.json").read_text())
    for measured,saved in zip(details, reference["validation_pairs"], strict=True):
        if any(abs(measured[k]-saved[k])>.02 for k in saved):
            raise ValueError("Per-patient historical comparison changed")
    write(out/"reproduced.json", dict(region_mae_hu=reproduced,patient_scores=details))
    print("Reproduced "+json.dumps(reproduced), flush=True)
    base = dict(seed=SEED, steps=STEPS, spacing_mm=1, roi_radius_mm=10,
                width=16, warm=True, lr=3e-4, weight=4., edge=0.)
    plans = [("fine-tune", {}, "Reuse features from the existing checkpoint"),
             ("matched-scratch", {"warm":False}, "Isolate weight initialization at the same width"),
             ("stronger-lesion-weight", {"weight":8.}, "Give the central lesion more influence"),
             ("edge-loss", {"edge":.10}, "Preserve edges in the forecast"),
             ("lower-learning-rate", {"lr":1e-4}, "Reduce disruption of useful weights"),
             ("lower-lesion-weight", {"weight":2.}, "Retain more surrounding anatomy"),
             ("larger-edge-loss", {"edge":.2}, "Test stronger edge preservation"),
             ("smaller-edge-loss", {"edge":.05}, "Test a weaker edge constraint")]
    plans.extend((f"learning-rate-{i}", {"lr": float(rate)}, "Test a different update size")
                 for i,rate in enumerate(np.geomspace(9e-5,1e-6,24)))
    progress = out/"progress.json"
    saved = json.loads(progress.read_text()) if progress.exists() else {"results":[],"best":None}
    results, best = saved["results"], saved["best"]
    done = {Path(r["checkpoint"]).parent.name for r in results}
    no_gain = len(results)-1-results.index(best) if best else 0
    if best:
        _, _, best_predictions = validation(load_model(Path(best["checkpoint"]),DEVICE), val_rows)
    stop = "planned configurations finished"
    for index,(name,updates,why) in enumerate(plans):
        if name in done:
            continue
        if no_gain == 3:
            stop = "three consecutive candidates without improvement"
            break
        starting = base if index<2 else best["config"]
        config = copy.copy(starting) | updates | {"rationale":why}
        if index>=2 and all(config[k]==starting[k] for k in updates):
            continue
        print(f"Starting {name}: {why}", flush=True)
        try:
            result, predictions = train(config,train_rows,val_rows,out/name,deadline)
        except TimeoutError as error:
            stop = str(error)
            break
        results.append(result)
        if best is None or result["region_mae_hu"]["patch"] < best["region_mae_hu"]["patch"]:
            best, best_predictions = result, predictions
            no_gain = 0
        else:
            no_gain += 1
        write(out/"progress.json", dict(results=results,best=best))
    report = dict(reproduced=reproduced, results=results, best=best, stop=stop)
    if best and best["region_mae_hu"]["patch"]<reproduced["cohort150"] and time.monotonic()<deadline:
        report["localized_detector_validation"] = detector_check(val_rows,best_predictions)
    write(out/"final.json", report)
    print(f"Finished: {stop}.", flush=True)


if __name__ == "__main__":
    main()
