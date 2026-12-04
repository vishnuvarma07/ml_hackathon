"""Run locked comparisons for LungTwin shape and existing nodule growth."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import SimpleITK as sitk
import torch

from src.audit_nlstx import links
from src.evaluate_nodule_detector import load_detector, match
from src.mesh import write_mesh
from src.model import configure, forecast, load_model
from src.nodule_alignment import refine
from src.preprocess import HIGH, LOW, lung_mask
from src.refine import surface_metrics
from src.train_nodule_patch import DEVICE, prepare

ROOT = Path("reports/target-cycle")
MANIFEST = Path("data/manifests/cohort1000-processed.json")
SHAPE_REFERENCE = Path("reports/cohort1000-run/prior/metrics.json")
GROWTH_MANIFEST = Path("data/manifests/nlstx-confirmation-processed.json")
GROWTH_LABELS = Path("reports/nodule-confirmation/native-audit/metrics.json")
PRIOR = Path("models/cohort150.pt")
PATCH = Path("reports/nodule-experiment-loop/larger-edge-loss/checkpoint.pt")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def paired(deltas):
    x = np.asarray(deltas)
    if not len(x):
        return None
    indices = np.random.default_rng(42).integers(len(x), size=(10000, len(x)))
    return dict(n=len(x), mean=float(x.mean()),
                ci95=np.percentile(x[indices].mean(axis=1), [2.5,97.5]).tolist(),
                wins=int((x>0).sum()), ties=int((x==0).sum()), losses=int((x<0).sum()))


def shape_assets(output, volumes, masks, fields):
    fig, axes = plt.subplots(2,4, figsize=(13,7), layout="constrained")
    z = int(np.argmax(masks["actual"].sum(axis=(1,2))))
    y = masks["actual"].shape[1]//2
    for i,name in enumerate(volumes):
        for ax,im,seg in ((axes[0,i],volumes[name][z],masks[name][z]),
                          (axes[1,i],volumes[name][:,y],masks[name][:,y])):
            ax.imshow(im, cmap="gray", vmin=-1000, vmax=200, origin="lower")
            ax.contour(seg, levels=[.5], colors="cyan", linewidths=.6)
            ax.set_title(name)
            ax.axis("off")
        write_mesh(output/f"{name}.ply",masks[name],*fields)
    fig.savefig(output/"shape-slices.png",dpi=140)
    plt.close(fig)


def surface_points(mask, interior, spacing):
    return np.argwhere((mask & ~ndimage.binary_erosion(mask)) & interior)*spacing


def compare_surfaces(mask, actual, coverage, interior, spacing, target, tree):
    points = surface_points(mask,interior,spacing)
    if not len(points) or not len(target):
        raise ValueError("No comparable interior lung surfaces")
    forward = tree.query(points)[0]
    reverse = cKDTree(points).query(target)[0]
    overlap = (mask & actual & coverage).sum()
    return dict(mean_surface_mm=float((forward.mean()+reverse.mean())/2),
                dice=float(2*overlap/((mask & coverage).sum()+(actual & coverage).sum())),
                hd95_mm=float(max(np.quantile(forward,.95),np.quantile(reverse,.95))))


def shape(model, smoke):
    output = ROOT/"shape"
    output.mkdir(exist_ok=True)
    archived = read(SHAPE_REFERENCE)["patients"]
    cases = {r["patient_id"]:r for r in read(MANIFEST) if r["split"]=="test" and r["preprocessing_status"]=="ready"}
    progress = output/"progress.json"
    scored = read(progress) if progress.exists() and not smoke else []
    for i,old in enumerate(archived[:1] if smoke else archived, 1):
        if i <= len(scored):
            if scored[i-1]["patient_id"] != old["patient_id"]:
                raise ValueError("Saved shape progress differs from frozen patient order")
            continue
        case = cases[old["patient_id"]]
        with np.load(case["path"],allow_pickle=False) as d:
            earlier = d["hu"].clip(LOW,HIGH)
            covered = d["covered"]
            region = d["lung"] & covered
            actual = d["later"].clip(LOW,HIGH)
            geometry = [d[k] for k in ("spacing_xyz","origin_xyz","direction_xyz")]
        raw = forecast(model,earlier,model.patch,DEVICE)
        base_mask = lung_mask(earlier)
        band = ndimage.binary_dilation(base_mask) & ~ndimage.binary_erosion(base_mask)
        refined = raw.copy()
        refined[band] = (raw[band]+earlier[band])*.5
        volumes = dict(copy=earlier,forecast=raw,refined=refined,actual=actual)
        spacing = geometry[0][::-1]
        interior = ndimage.binary_erosion(covered)
        masks, mask_errors = {"copy":base_mask}, {}
        for name in ("forecast","refined","actual"):
            try:
                masks[name] = lung_mask(volumes[name])
            except ValueError as error:
                mask_errors[name] = str(error)
        target = surface_points(masks["actual"],interior,spacing) if "actual" in masks else np.empty((0,3))
        tree = cKDTree(target)
        row = dict(patient_id=case["patient_id"])
        for name in ("copy","forecast","refined"):
            row[name] = {"lung_mae_hu":float(np.abs(volumes[name][region]-actual[region]).mean())}
            try:
                if name not in masks or not len(target):
                    continue
                measured = compare_surfaces(masks[name],masks["actual"],covered,interior,spacing,target,tree)
                if smoke:
                    reference = surface_metrics(masks[name],masks["actual"],covered,spacing)
                    if any(abs(v-reference[k])>1e-8 for k,v in measured.items()):
                        raise ValueError("Nearest-surface implementations differ")
                row[name].update(measured)
            except ValueError:
                pass
        for name, archived_name in (("copy","baseline"),("forecast","model")):
            if abs(row[name]["lung_mae_hu"]-old[f"{archived_name}_lung_mae_hu"])>.05:
                raise ValueError("Whole-lung baseline did not reproduce")
            previous = old.get("geometry",{}).get(archived_name)
            if previous and abs(row[name]["mean_surface_mm"]-previous["mean_surface_mm"])>.02:
                raise ValueError("Surface baseline did not reproduce")
        if i==1 and not mask_errors:
            shape_assets(output,volumes,masks,geometry)
        if mask_errors:
            row["mask_errors"] = mask_errors
        scored.append(row)
        if not smoke:
            save(progress,scored)
        if i%10==0:
            print(f"Shape evaluated {i}/{len(archived)}",flush=True)
    summary = {}
    for key in ("lung_mae_hu","mean_surface_mm","dice","hd95_mm"):
        common = [r for r in scored if all(key in r[n] for n in ("copy","forecast","refined"))]
        if not common:
            continue
        summary[key] = dict(means={n:float(np.mean([r[n][key] for r in common]))
                                   for n in ("copy","forecast","refined")})
        for name in ("forecast","refined"):
            summary[key][name+"_vs_copy"] = paired([(r["copy"][key]-r[name][key])*(-1 if key=="dice" else 1)
                                                    for r in common])
    save(output/"metrics.json",dict(count=len(scored),summary=summary,patients=scored))
    print("SHAPE",json.dumps(summary),flush=True)


def growth(model):
    output = ROOT/"growth"
    output.mkdir(exist_ok=True)
    detector = load_detector(DEVICE)
    candidate = load_model(PATCH,DEVICE)
    labels = {r["patient_id"]:r for r in read(GROWTH_LABELS)["links"] if r["status"]=="verified"}
    source = [r for r in read(GROWTH_MANIFEST) if r["preprocessing_status"]=="ready" and r["patient_id"] in labels]
    eligible, exclusions = [], Counter()
    for i,(case, annotations) in enumerate(links(source),1):
        label = labels[case["patient_id"]]
        t0,t1 = (np.asarray(label[k]) for k in ("t0_center_lps","t1_center_lps"))
        path = Path(case["path"])
        with np.load(path) as data:
            direction,spacing = data["direction_xyz"],data["spacing_xyz"]
            center = (np.linalg.solve(direction,t0-data["origin_xyz"])/spacing)[::-1]
            width = max(12.,label["t0_box_span_mm"]/2+5)
            if width >= 32:
                exclusions["no registration shell"]+=1
                continue
            shift = refine(data["hu"],data["later"],data["covered"],center,spacing[::-1],width)
        rigid = np.asarray(sitk.ReadTransform(str(path.with_suffix(".h5"))).GetInverse().TransformPoint(tuple(t1)))
        target = rigid-direction@shift[::-1]
        offset = float(np.linalg.norm(target-t0))
        if not np.isfinite(offset) or offset>8:
            exclusions["aligned centers more than 8 mm apart or invalid"]+=1
            continue
        try:
            x,y,covered,older = prepare(case|{"split":"val"},annotations,model)
        except (RuntimeError,ValueError,OSError):
            exclusions["patch preparation or coverage"]+=1
            continue
        with torch.inference_mode():
            pred = candidate(torch.from_numpy(x)[None,None].to(DEVICE))[0,0].cpu().numpy().clip(0,1)
        results = {}
        for name,volume in (("earlier",x),("current",older),("patch",pred),("actual",y)):
            image = sitk.GetImageFromArray(volume*(HIGH-LOW)+LOW)
            image.SetOrigin(tuple(t0-23.5))
            hit = match(detector,image,t0,DEVICE)
            if hit is not None and np.linalg.norm(np.asarray(hit["center_lps"])-(t0 if name=="earlier" else target))<=8:
                results[name]=hit["axial_box_span_mm"]
        row = dict(patient_id=case["patient_id"],offset_mm=offset,
                   rigid_offset_mm=float(np.linalg.norm(rigid-t0)), matched=results,
                   observed=label["delta_mm"])
        if "earlier" in results:
            row["errors"] = {name:abs(span-results["earlier"]-row["observed"])
                             for name,span in results.items() if name!="earlier"}
        eligible.append(row)
        if i%10==0:
            print(f"Growth processed {i}/{len(source)}",flush=True)
    summary = {}
    for name in ("current","patch","actual"):
        common = [r for r in eligible if name in r.get("errors",{})]
        summary[name] = dict(detected=sum(name in r["matched"] for r in eligible),
                             missed=sum(name not in r["matched"] for r in eligible),
                             measurable=len(common),paired=paired([abs(r["observed"])-r["errors"][name] for r in common]),
                             mae_mm=float(np.mean([r["errors"][name] for r in common])) if common else None,
                             zero_mae_mm=float(np.mean([abs(r["observed"]) for r in common])) if common else None)
    common = [r for r in eligible if {"current","patch","actual"}<=r.get("errors",{}).keys()]
    common_mae = ({name:float(np.mean([r["errors"][name] for r in common])) for name in ("current","patch","actual")}
                  | {"zero":float(np.mean([abs(r["observed"]) for r in common]))}) if common else None
    save(output/"metrics.json",dict(linked_ready=len(source),eligible=len(eligible),exclusions=exclusions,
          baseline_detected=sum("earlier" in r["matched"] for r in eligible),
          common_count=len(common),common_mae_mm=common_mae,summary=summary,patients=eligible))
    print("GROWTH",json.dumps(dict(eligible=len(eligible),common_count=len(common),common_mae=common_mae,summary=summary)),flush=True)


def main():
    smoke = "--smoke" in sys.argv
    ROOT.mkdir(exist_ok=True)
    configure(42,DEVICE)
    started = time.monotonic()
    save(ROOT/"protocol.json",dict(seed=42,shape=dict(target_mm=2.89,relative_hu_gain=.10,patient_win_rate=.80,
         boundary_mode="50% baseline intensity in one-voxel inner/outer band"),
         growth=dict(target="lower paired box-span MAE than zero change",radius_mm=8),
         new_lesions=dict(relative_hu_gain=.05,visibility="more localized matches than copy"),
         hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 (MANIFEST,SHAPE_REFERENCE,GROWTH_MANIFEST,GROWTH_LABELS,PRIOR,PATCH)}))
    model = load_model(PRIOR,DEVICE)
    shape(model,smoke)
    if not smoke:
        growth(model)
    save(ROOT/"runtime.json",dict(seconds=time.monotonic()-started,
                                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
