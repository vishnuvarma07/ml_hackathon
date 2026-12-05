"""Matched 2 mm and finer in-plane patch experiment using local longitudinal CTs."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
import SimpleITK as sitk
import torch

from src.measure_internal_anatomy import segment, native_points, compare
from src.model import configure, forecast, load_model, normalize
from src.preprocess import HIGH, LOW, load_series
from src.target_cycle import paired, read, save

OUT=Path("reports/anatomy-resolution-trial")
OLD=Path("reports/internal-anatomy")
PRIOR=Path("models/cohort150.pt")
MANIFEST=Path("data/manifests/cohort1000-processed.json")
DEVICE=torch.device("cuda")
SEED=42
STEPS=160
EXTENT=np.array([128.,128.,96.])
IDENTITY=sitk.Transform(3,sitk.sitkIdentity)


def roster():
    path=OUT/"protocol.json"
    if path.exists():
        frozen=read(path)
        if frozen["checkpoint_sha256"]!=hashlib.sha256(PRIOR.read_bytes()).hexdigest():
            raise ValueError("Checkpoint changed after protocol freeze")
        return frozen
    smoke=read(OLD/"protocol.json")["cases"]
    excluded={str(row["patient_id"]) for row in smoke}
    for manifest in Path("data/manifests").glob("*.json"):
        rows=read(manifest)
        if isinstance(rows,list):
            excluded.update(str(row["patient_id"]) for row in rows
                            if isinstance(row,dict) and row.get("split")=="test")
    full=read(MANIFEST)
    choose=lambda split,n: sorted([r for r in full if r["split"]==split and r["preprocessing_status"]=="ready"
                                    and str(r["patient_id"]) not in excluded],
                                   key=lambda r:hashlib.sha256(
                                       f"resolution:{SEED}:{r['patient_id']}".encode()).digest())[:n]
    frozen=dict(smoke=smoke,train=choose("train",12),validation=choose("val",3),seed=SEED,
                steps=STEPS,checkpoint_sha256=hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
                patch_extent_xyz_mm=EXTENT.tolist(),threshold_mm=2.,
                fine_grid="1 mm in-plane, baseline acquired through-plane spacing; dimensions divisible by four",
                gate="positive mean centerline recall gain in either structure on the three smoke cases",
                segmenter=dict(version=version("TotalSegmentator"),task="lung_vessels"),
                evaluation="three fixed validation patches. shared covered interior and native automatic references",
                excluded_test_patient_count=len(excluded))
    if len(frozen["train"])!=12 or len(frozen["validation"])!=3:
        raise ValueError("Insufficient frozen training or validation cases")
    save(path,frozen)
    return frozen


def image(values, geometry):
    result=sitk.GetImageFromArray(values.astype(np.float32,copy=False))
    result.SetSpacing(tuple(geometry[0]))
    result.SetOrigin(tuple(geometry[1]))
    result.SetDirection(tuple(geometry[2].ravel()))
    return result


def reference_grid(frame,spacing,center=None):
    direction=np.asarray(frame.GetDirection()).reshape(3,3)
    if center is None:
        origin=frame.GetOrigin()
        size=tuple(int(np.floor((n-1)*a/b))+1 for n,a,b in zip(frame.GetSize(),frame.GetSpacing(),spacing))
    else:
        cells=np.maximum(4,np.round(EXTENT/np.asarray(spacing)/4).astype(int)*4)
        size=tuple(map(int,cells))
        origin=tuple(center-direction@(np.asarray(spacing)*(cells-1)/2))
    grid=sitk.Image(size,sitk.sitkFloat32)
    grid.SetSpacing(tuple(spacing))
    grid.SetOrigin(origin)
    grid.SetDirection(frame.GetDirection())
    return grid


def resample(source,grid,transform=IDENTITY,mask=False):
    order=sitk.sitkNearestNeighbor if mask else sitk.sitkLinear
    return sitk.Resample(source,grid,transform,order,0. if mask else float(LOW),sitk.sitkFloat32)


def series(case,index):
    scan=case["scans"][index]
    return load_series(Path("data/raw")/scan["series_id"],scan["series_id"],case["patient_id"],expected=scan)


def framework(case):
    path=Path(case["path"])
    with np.load(path,allow_pickle=False) as d:
        geometry=[d[k] for k in ("spacing_xyz","origin_xyz","direction_xyz")]
        later=d["later"].clip(LOW,HIGH)
        first=d["hu"]
        baseline_lung=d["lung"]
        valid=ndimage.binary_erosion(baseline_lung & d["covered"])
        frame=image(later,geometry)
        center=frame.TransformContinuousIndexToPhysicalPoint(tuple(
            np.asarray(ndimage.center_of_mass(baseline_lung))[::-1]))
    return frame,image(valid,geometry),center,sitk.ReadTransform(str(path.with_suffix(".h5"))),first,geometry


def clip(im):
    return sitk.Clamp(im,lowerBound=float(LOW),upperBound=float(HIGH))


def resolution_test(protocol,deadline):
    path=OUT/"resampling-progress.json"
    rows=read(path) if path.exists() else []
    for i,case in enumerate(protocol["smoke"],1):
        if len(rows)>=i or time.monotonic()>=deadline:
            continue
        started=time.monotonic()
        frame,inside,_,rigid,_,_=framework(case)
        native=series(case,1)
        earlier=series(case,0)
        fine=reference_grid(frame,(1.,1.,earlier.GetSpacing()[2]))
        fine_ct=clip(resample(native,fine,rigid))
        all_masks={
            "native":segment(native,OLD/f"case-{i:02}/real_native"),
            "coarse":segment(frame,OLD/f"case-{i:02}/real_2mm"),
            "fine":segment(fine_ct,OUT/f"smoke-{i:02}/real_fine")}
        valid=sitk.GetArrayFromImage(inside)>0
        fine_valid=sitk.GetArrayFromImage(resample(inside,fine,mask=True))>0
        # Test that the instrument accepts its own centerline and rejects a large displacement.
        check=np.zeros((10,10,10),dtype=bool)
        check[2:8,4,4]=True
        points=np.column_stack((np.full(6,4),np.full(6,4),np.arange(2,8)))
        probe=sitk.Image([10,10,10],sitk.sitkFloat32)
        if compare(check,check,probe,points)["native_centerline_recall"]!=1:
            raise ValueError("Centerline identity smoke failed")
        if compare(check,check,probe,points+20)["native_centerline_recall"]!=0:
            raise ValueError("Centerline displacement smoke failed")
        row=dict(case=i,native_spacing_xyz=native.GetSpacing(),fine_spacing_xyz=fine.GetSpacing(),scores={})
        for label,mask in all_masks["native"].items():
            ref=native_points(mask,native,rigid,frame,valid)
            row["scores"][label]={"reference_points":len(ref)}
            for name,grid,coverage in (("coarse",frame,valid),("fine",fine,fine_valid)):
                estimate=all_masks[name][label]&coverage
                row["scores"][label][name]=compare(estimate,estimate,grid,ref)["native_centerline_recall"]
        row["seconds"]=time.monotonic()-started
        rows.append(row)
        save(path,rows)
        print("RESAMPLING",row,flush=True)
    summary={label:paired([r["scores"][label]["fine"]-r["scores"][label]["coarse"] for r in rows
                          if r["scores"][label]["fine"] is not None and r["scores"][label]["coarse"] is not None])
             for label in ("airways","vessels")}
    save(OUT/"resampling.json",dict(cases=len(rows),fine_minus_2mm=summary,patients=rows))
    return len(rows)==len(protocol["smoke"]) and any(m and m["mean"]>0 for m in summary.values())


def patches(case):
    frame,inside,center,rigid,earlier_2mm,geometry=framework(case)
    native_first,native_later=series(case,0),series(case,1)
    result={}
    for name,spacing in (("coarse",(2.,2.,2.)),("fine",(1.,1.,native_first.GetSpacing()[2]))):
        grid=reference_grid(frame,spacing,center)
        first=clip(resample(native_first,grid))
        target=clip(resample(native_later,grid,rigid))
        mask=sitk.GetArrayFromImage(resample(inside,grid,mask=True))>0
        if mask.sum()<1000:
            raise ValueError("Too few shared interior lung voxels")
        result[name]=(first,target,mask,grid)
    return result,(native_later,rigid,earlier_2mm,geometry)


def fit(training,name,deadline):
    directory=OUT/f"baseline-centered-{name}"
    directory.mkdir(exist_ok=True)
    checkpoint=directory/"checkpoint.pt"
    if (directory/"training.json").exists():
        return load_model(checkpoint,DEVICE)
    configure(SEED,DEVICE)
    rng=np.random.default_rng(SEED)
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    model=load_model(PRIOR,DEVICE).train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5)
    first,target,valid=(torch.from_numpy(a)[None,None].to(DEVICE) for a in training[0])
    with torch.autocast("cuda",dtype=torch.bfloat16):
        smoke_loss=((model(first).float()-target).abs()*valid).sum()/valid.sum()
    if not torch.isfinite(smoke_loss):
        raise ValueError("CUDA smoke test produced a nonfinite loss")
    smoke_loss.backward()
    optimizer.zero_grad(set_to_none=True)
    del first,target,valid,smoke_loss
    print(f"{name} CUDA forward and backward smoke passed",flush=True)
    for step in range(1,STEPS+1):
        if time.monotonic()>=deadline:
            raise TimeoutError("Experiment exceeded its time budget")
        x,y,mask=training[rng.integers(len(training))]
        x,y,mask=(torch.from_numpy(a)[None,None].to(DEVICE) for a in (x,y,mask))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            estimate=model(x).float()
        loss=((estimate-y).abs()*mask).sum()/mask.sum()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training step")
        loss.backward()
        optimizer.step()
        if step in (1,STEPS):
            print(f"{name} step {step}/{STEPS} loss {loss.item():.4f}",flush=True)
    torch.save(dict(width=model.first[0].out_channels,patch=64,state=model.state_dict()),checkpoint)
    save(directory/"training.json",dict(checkpoint=str(checkpoint),steps=STEPS,seed=SEED,lr=5e-5,
         checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
         training_shapes_zyx=sorted({a.shape for a,_,_ in training}),
         resolution=name,loss="covered interior HU MAE",seconds=time.monotonic()-started,
         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
    return model.eval()


def prediction(model, first):
    x=normalize(sitk.GetArrayFromImage(first))
    with torch.inference_mode():
        out=model(torch.from_numpy(x)[None,None].to(DEVICE))[0,0].cpu().numpy().clip(0,1)*(HIGH-LOW)+LOW
    result=sitk.GetImageFromArray(out)
    result.CopyInformation(first)
    return result


def show(folder,methods,masks,reference):
    names=("actual","copy","fine_copy","current","coarse","fine")
    fig,axes=plt.subplots(1,len(names),figsize=(15,4),layout="constrained")
    z=int(np.argmax(masks["actual"]["airways"].sum(axis=(1,2))))
    for ax,name in zip(axes,names):
        im=sitk.GetArrayFromImage(resample(methods[name],reference))[z]
        ax.imshow(im,cmap="gray",vmin=-1000,vmax=200,origin="lower")
        for key,color in (("airways","cyan"),("vessels","orange")):
            layer=masks[name][key][z]
            if layer.any():
                ax.contour(layer,levels=[.5],colors=color,linewidths=.6)
        ax.set_title(name)
        ax.axis("off")
    fig.savefig(folder/"comparison.png",dpi=140)
    plt.close(fig)


def evaluate(protocol,models,deadline):
    path=OUT/"baseline-centered-validation-progress.json"
    done=read(path) if path.exists() else []
    exclusions=OUT/"baseline-centered-validation-exclusions.json"
    excluded=read(exclusions) if exclusions.exists() else []
    finished={row["case"] for row in done+excluded}
    prior=load_model(PRIOR,DEVICE)
    for index,case in enumerate(protocol["validation"],1):
        if index in finished or time.monotonic()>=deadline:
            continue
        started=time.monotonic()
        folder=OUT/f"baseline-centered-validation-{index:02}"
        try:
            data,(native,rigid,early,geometry)=patches(case)
        except (ValueError,RuntimeError,OSError) as error:
            excluded.append(dict(case=index,error=str(error)))
            save(exclusions,excluded)
            continue
        base,target,interior,grid=data["coarse"]
        fine_base,fine_target,fine_interior,fine_grid=data["fine"]
        prior_volume=forecast(prior,early,prior.patch,DEVICE)
        in_grid=tuple(np.asarray(grid.GetSize())*grid.GetSpacing())
        fine_in_grid=tuple(np.asarray(fine_grid.GetSize())*fine_grid.GetSpacing())
        methods={"actual":fine_target,"copy":base,"fine_copy":fine_base,
                 "current":resample(image(prior_volume,geometry),grid),
                 "coarse":prediction(models["coarse"],base),
                 "fine":prediction(models["fine"],fine_base)}
        native_masks=segment(native,folder/"native")
        overlap=sitk.GetArrayFromImage(resample(image(interior,(
            grid.GetSpacing(),grid.GetOrigin(),np.asarray(grid.GetDirection()).reshape(3,3))),fine_grid,mask=True))>0
        valid=fine_interior & overlap
        ref_data=sitk.GetArrayFromImage(fine_target)
        scores=dict(case=index,physical_fov_xyz_mm={"coarse":in_grid,"fine":fine_in_grid},
                    native_spacing_xyz=native.GetSpacing(),common_voxels=int(valid.sum()),metrics={})
        if not valid.any():
            raise ValueError("No common anatomical region")
        masks={}
        for name,volume in methods.items():
            print(f"Validation {index}: segmenting {name}",flush=True)
            labels=segment(volume,folder/name)
            masks[name]={key:(sitk.GetArrayFromImage(resample(image(mask,(
              volume.GetSpacing(),volume.GetOrigin(),np.asarray(volume.GetDirection()).reshape(3,3))),
              fine_grid,mask=True))>0)&valid for key,mask in labels.items()}
        for name,volume in methods.items():
            estimate=sitk.GetArrayFromImage(resample(volume,fine_grid))
            scores["metrics"][name]={"patch_mae_hu":float(np.abs(estimate[valid]-ref_data[valid]).mean())}
            for key in native_masks:
                ref=native_points(native_masks[key],native,rigid,fine_grid,valid)
                metric=compare(masks[name][key],masks["actual"][key],fine_grid,ref)
                scores["metrics"][name][key]={
                    "dice_vs_actual_fine":metric["dice_vs_real_2mm"],
                    "native_centerline_recall":metric["native_centerline_recall"],
                    "native_reference_points":len(ref)}
        show(folder,methods,masks,fine_grid)
        scores["seconds"]=time.monotonic()-started
        done.append(scores)
        save(path,done)
        print(f"Validation {index}/{len(protocol['validation'])} scored",flush=True)
    summary={}
    for key in ("airways","vessels"):
        summary[key]={}
        for metric in ("native_centerline_recall","dice_vs_actual_fine"):
            valid_rows=[r["metrics"] for r in done if all(
                row[key][metric] is not None for row in r["metrics"].values())]
            means={n:float(np.mean([r[n][key][metric] for r in valid_rows]))
                   for n in valid_rows[0]} if valid_rows else {}
            summary[key][metric]=dict(n=len(valid_rows),means=means,
                 fine_minus_coarse=paired([r["fine"][key][metric]-r["coarse"][key][metric] for r in valid_rows]),
                 fine_minus_copy=paired([r["fine"][key][metric]-r["copy"][key][metric] for r in valid_rows]),
                 fine_minus_fine_copy=paired([r["fine"][key][metric]-r["fine_copy"][key][metric] for r in valid_rows]))
    hu={n:float(np.mean([r["metrics"][n]["patch_mae_hu"] for r in done]))
        for n in done[0]["metrics"]} if done else {}
    return dict(cases=len(done),exclusions=excluded,summary=summary,patch_mae_hu=hu,patients=done)


def main():
    start=time.monotonic()
    OUT.mkdir(exist_ok=True)
    budget=OUT/"budget.json"
    if not budget.exists():
        save(budget,{"ends_epoch":time.time()+4*3600})
    deadline=start+max(0,read(budget)["ends_epoch"]-time.time())
    configure(SEED,DEVICE)
    protocol=roster()
    gate=resolution_test(protocol,deadline)
    if os.environ.get("LUNGTWIN_RESOLUTION_PHASE")=="resampling":
        return
    amendment=dict(patch_center="baseline lung mask centroid; follow-up coverage is used only for labels and scoring",
                   extra_control="copy-forward on the finer grid", retained_splits=True,
                   starting_checkpoint=str(PRIOR), seed=SEED, steps=STEPS,
                   optimizer="AdamW, learning rate 5e-5", mixed_precision="bfloat16",
                   discarded_attempt="initial crop center used the joint coverage mask; those training artifacts are ineligible",
                   runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    amendment_path=OUT/"protocol-amendment.json"
    if amendment_path.exists() and read(amendment_path)!=amendment:
        raise ValueError("The baseline-centered protocol changed on resume")
    save(amendment_path,amendment)
    result={"training_triggered":gate}
    if gate and time.monotonic()<deadline:
        training={"coarse":[],"fine":[]}
        exclusions=[]
        for i,case in enumerate(protocol["train"],1):
            if time.monotonic()>=deadline:
                break
            try:
                rows,_=patches(case)
            except (ValueError,RuntimeError,OSError) as error:
                exclusions.append({"case":i,"error":str(error)})
                continue
            for name,(x,y,mask,grid) in rows.items():
                training[name].append((normalize(sitk.GetArrayFromImage(x)),normalize(sitk.GetArrayFromImage(y)),mask))
            print(f"Prepared training pair {i}/{len(protocol['train'])}",flush=True)
        save(OUT/"training-roster-result.json",dict(count=len(training["fine"]),exclusions=exclusions))
        if not training["fine"]:
            raise ValueError("No training patches passed coverage checks")
        models={name:fit(training[name],name,deadline) for name in training}
        result["validation"]=evaluate(protocol,models,deadline)
    result.update(seconds=time.monotonic()-start,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    save(OUT/"result.json",result)
    print({k:v for k,v in result.items() if k!="validation"},flush=True)


if __name__=="__main__":
    main()
