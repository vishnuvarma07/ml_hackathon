"""Audit automatic airway/vessel agreement and losses in the 2 mm CT pipeline."""
import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk
import torch
from totalsegmentator.python_api import totalsegmentator

from src.evaluate_nodule_detector import image_on_grid
from src.model import configure, forecast, load_model
from src.preprocess import HIGH, LOW, load_series
from src.target_cycle import paired, read, save

ROOT = Path("reports/internal-anatomy")
PILOT = Path("reports/internal-detail-pilot")
PRIOR = Path("models/cohort150.pt")
EDGE = PILOT/"interior/checkpoint.pt"
TASK = "lung_vessels"
LIMIT_MM = 2.0
DEVICE = torch.device("cuda")


def segment(image, directory):
    directory.mkdir(exist_ok=True,parents=True)
    labels = ("lung_airways","lung_arteries","lung_veins")
    paths = [directory/f"{name}.nii.gz" for name in labels]
    if not all(p.exists() for p in paths):
        source=directory/"source.nii.gz"
        sitk.WriteImage(image,str(source),True)
        totalsegmentator(source,directory,task=TASK,device="gpu",quiet=True,
                         nr_thr_resamp=1,nr_thr_saving=1)
    masks=[]
    for path in paths:
        mask=sitk.ReadImage(str(path))
        if mask.GetSize()!=image.GetSize() or not np.allclose(
            mask.GetDirection()+mask.GetOrigin()+mask.GetSpacing(),
            image.GetDirection()+image.GetOrigin()+image.GetSpacing(),atol=1e-4):
            raise ValueError("Segmentation geometry differs from source CT")
        masks.append(sitk.GetArrayFromImage(mask)>0)
    return {"airways":masks[0],"vessels":masks[1]|masks[2]}


def physical(image, indices):
    return np.asarray(image.GetOrigin()) + (
        indices[:,::-1]*image.GetSpacing())@np.asarray(image.GetDirection()).reshape(3,3).T


def native_points(mask,image,rigid,grid,inside):
    indices=np.argwhere(skeletonize(mask))
    world=physical(image,indices)
    inverse=rigid.GetInverse()
    if not len(world):
        return world
    points=np.asarray([inverse.TransformPoint(tuple(p)) for p in world])
    direction=np.asarray(grid.GetDirection()).reshape(3,3)
    positions=((points-grid.GetOrigin())@direction/np.asarray(grid.GetSpacing()))[:,::-1]
    valid=ndimage.map_coordinates(inside.astype(np.uint8),positions.T,order=0)>0
    return points[valid]


def compare(mask, reference, grid, points):
    dice=float(2*(mask & reference).sum()/(mask.sum()+reference.sum())) if mask.any() or reference.any() else None
    indices=np.argwhere(skeletonize(mask))
    if not len(points):
        return {"dice_vs_real_2mm":dice,"native_centerline_recall":None}
    candidate=physical(grid,indices)
    recall=float((cKDTree(candidate).query(points)[0]<=LIMIT_MM).mean()) if len(candidate) else 0.
    return {"dice_vs_real_2mm":dice,"native_centerline_recall":recall}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit",type=int,default=3)
    args=parser.parse_args()
    started=time.monotonic()
    configure(42,DEVICE)
    ROOT.mkdir(exist_ok=True)
    validation=read(PILOT/"protocol.json")["splits"]["val"][:args.limit]
    protocol=dict(cases=validation,segmentation_task=TASK,totalsegmentator_version=version("TotalSegmentator"),
                  centerline_tolerance_mm=LIMIT_MM,interior_erosion_voxels=1,
                  checkpoints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (PRIOR,EDGE)})
    frozen=ROOT/"protocol.json"
    if frozen.exists() and read(frozen)!=protocol:
        raise ValueError("Pilot roster or checkpoint changed; use the original protocol")
    save(frozen,protocol)
    models={"current":load_model(PRIOR,DEVICE),"edge":load_model(EDGE,DEVICE)}
    progress=ROOT/"progress.json"
    rows=read(progress) if progress.exists() else []
    for index,case in enumerate(validation,1):
        if index<=len(rows):
            continue
        folder=ROOT/f"case-{index:02}"
        path=Path(case["path"])
        native=load_series(Path("data/raw")/case["scans"][1]["series_id"],
                           case["scans"][1]["series_id"],case["patient_id"],expected=case["scans"][1])
        rigid=sitk.ReadTransform(str(path.with_suffix(".h5")))
        with np.load(path,allow_pickle=False) as data:
            earlier=data["hu"]
            actual=data["later"].clip(LOW,HIGH)
            grid=image_on_grid(actual,data)
            inside=ndimage.binary_erosion(data["lung"] & data["covered"])
            volumes={"real_2mm":grid,"copy":image_on_grid(earlier.clip(LOW,HIGH),data)}
            for label,model in models.items():
                volumes[label]=image_on_grid(forecast(model,earlier,model.patch,DEVICE),data)
        native_masks=segment(native,folder/"real_native")
        print(f"Case {index}: native segmentation complete",flush=True)
        masks={name:segment(image,folder/name) for name,image in volumes.items()}
        row={"case":index,"native_spacing_xyz":native.GetSpacing(),"structures":{}}
        for label in native_masks:
            points=native_points(native_masks[label],native,rigid,grid,inside)
            reference=masks["real_2mm"][label]&inside
            row["structures"][label]={"native_reference_centerline_points":len(points)}
            for name,prediction in masks.items():
                row["structures"][label][name]=compare(prediction[label]&inside,reference,grid,points)
        rows.append(row)
        save(progress,rows)
        print(f"Case {index}/{len(validation)} scored",flush=True)
    summary={}
    for label in ("airways","vessels"):
        values=[r["structures"][label] for r in rows]
        summary[label]={}
        for key in ("dice_vs_real_2mm","native_centerline_recall"):
            summary[label][key]={}
            for name in ("real_2mm","copy","current","edge"):
                scores=[v[name][key] for v in values if v[name][key] is not None]
                summary[label][key][name]={"n":len(scores),"mean":float(np.mean(scores)) if scores else None}
        eligible=[v for v in values if all(v[n]["native_centerline_recall"] is not None for n in ("current","edge"))]
        summary[label]["edge_minus_current"]=paired([v["edge"]["native_centerline_recall"]
                                                    -v["current"]["native_centerline_recall"] for v in eligible])
    save(ROOT/"result.json",dict(cases=len(rows),summary=summary,seconds=time.monotonic()-started,
                                peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20))
    print(summary,flush=True)


if __name__=="__main__":
    main()
