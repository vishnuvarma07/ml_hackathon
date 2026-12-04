"""Train on development patients and save resumable target experiments."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
from pathlib import Path
from threading import Event, Thread
import time

import numpy as np
import requests
from scipy import ndimage
from scipy.spatial import cKDTree
import torch

from src.audit_nlstx import CSV_SHA256, CSV_URL, links, native_box
from src.catalog import records
from src.data import session
from src.evaluate_published_nodules import workbook
from src.model import configure, forecast, load_model
from src.preprocess import HIGH, LOW, lung_mask
from src.refine import training_loss
from src.target_cycle import MANIFEST, PRIOR, compare_surfaces, paired, read, save, shape_assets, surface_points
from src.train import load_case, sample
from src.train_nodule_patch import DEVICE

ROOT = Path("reports/target-training-loop")
SEED = 42
ROSTER = Path("reports/nodule-development/experiments/frozen-roster.json")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    seen, excluded = set(), set()
    for path in Path("data/manifests").glob("*.json"):
        content = read(path)
        if not isinstance(content,list):
            continue
        for row in content:
            if not isinstance(row,dict) or "patient_id" not in row:
                continue
            pid = str(row["patient_id"])
            seen.add(pid)
            if row.get("split")=="test" or path.stem.startswith(("nlstx-confirmation","tcia-incident","published-nodule")):
                excluded.add(pid)
    shape = {}
    for split,count in (("train",24),("val",20)):
        ready = [r for r in read(MANIFEST) if r["split"]==split
                 and r["preprocessing_status"]=="ready" and str(r["patient_id"]) not in excluded]
        shape[split] = sorted(ready,key=lambda r:hashlib.sha256(
            f"shape:{SEED}:{r['patient_id']}".encode()).digest())[:count]
    growth = [r for r in read(ROSTER) if r["preprocessing_status"]=="ready"]
    if any(r["split"] not in ("train","val") or str(r["patient_id"]) in excluded for r in growth):
        raise ValueError("Growth development roster crosses a reserved test split")
    protocol = dict(seed=SEED,shape=shape,growth=growth,excluded=sorted(excluded),known=sorted(seen),
                    checkpoint_hash=digest(PRIOR),
                    growth_reference_hash=digest(Path("reports/nodule-experiment-loop/larger-edge-loss/checkpoint.pt")),
                    targets=dict(surface="mean distance <= copy",hu_gain=.10,win_rate=.80,
                                 growth="mean paired size error below zero change; report uncertainty",
                                 new_lesions=">=5% lower HU error and more localized matches than copy"))
    path = ROOT/"protocol.json"
    if path.exists():
        saved = read(path)
        if saved["checkpoint_hash"]!=protocol["checkpoint_hash"]:
            raise ValueError("Checkpoint changed since the run was frozen")
        return saved
    save(path,protocol)
    return protocol


def audit(protocol):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = dict(utc=stamp,command="python -m src.target_training_loop --audit-only",sources={})
    sources = report["sources"]
    try:
        positive = Counter((str(r["pid"]),r["study_yr"]) for r in workbook("pointannotations_all_dicomslices_pnl")
                           if r["pseudo_nl"]==0)
        matches = [r for r in workbook("regpairs_all") if (str(r["pid"]),r["study_yr"]) in positive
                   and r.get("SeriesInstanceUID_b") and r.get("SeriesInstanceUID_fu")]
        unseen = {str(r["pid"]) for r in matches}-set(protocol["known"])
        sources["TCIA"] = dict(url="https://www.cancerimagingarchive.net/analysis-result/nlst-new-lesion-longct/",
                              access="public CC BY 4.0 annotation tables",exact_uid_rows=len(matches),
                              unseen_positive_patients=len(unseen),adjudicated_negative_scans=0,
                              reserved_pairs=len(read(Path("data/manifests/tcia-incident-t1-t2-reserved.json"))),
                              decision="Keep reserve blinded; public release provides selected positive findings")
    except (ValueError,requests.RequestException,OSError) as error:
        sources["TCIA"] = {"error":str(error)}
    try:
        response = requests.get(CSV_URL,timeout=30)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=CSV_SHA256:
            raise ValueError("Published annotation file changed")
        grouped = defaultdict(dict)
        known = set(protocol["known"])
        for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))):
            if row["PID"] not in known and row["Abnormality UID"] and row["study_yr"] in ("0","1"):
                grouped[row["PID"],row["Abnormality UID"]].setdefault(row["study_yr"],[]).append(row)
        pairs = {}
        for (pid,_),visits in sorted(grouped.items()):
            if set(visits)=={"0","1"} and all(len(v)==1 for v in visits.values()):
                pairs.setdefault(pid,[visits[t][0]["seriesinstanceuids"] for t in ("0","1")])
        verified, size = 0,0
        with session() as client:
            for pid,uids in list(pairs.items())[:8]:
                catalog = {r["SeriesInstanceUID"]:r for r in records(client,"getSeries",Collection="NLST",PatientID=pid)
                           if str(r["PatientID"])==pid and r["Modality"]=="CT"}
                if all(uid in catalog and int(catalog[uid].get("FileSize") or 0)>0 for uid in uids):
                    verified+=1
                    size+=sum(int(catalog[uid]["FileSize"]) for uid in uids)
        sources["NLSTx"] = dict(url=CSV_URL,access="public annotation CSV, MIT repository; source CT from TCIA",
                               unused_linked_patients=len(pairs),series_verified_sample=verified,
                               sampled_archive_gib=size/2**30,decision="Candidate growth labels; metadata sample only")
    except (ValueError,requests.RequestException,OSError) as error:
        sources["NLSTx"] = {"error":str(error)}
    for name,url,marker,decision in (
        ("IDC","https://portal.imaging.datacommons.cancer.gov/analysis_results/TotalSegmentator-CT-Segmentations/",
         "TotalSegmentator","Automatic SEG references; paired exact CT mapping and file sizes still unverified"),
        ("CDAS","https://cdas.cancer.gov/datasets/nlst/","Comparison Read Abnormalities",
         "Controlled clinical tables; adjudicated scan-negative coverage and exact series linkage unverified")):
        try:
            response = requests.get(url,timeout=25)
            response.raise_for_status()
            sources[name] = dict(url=url,catalog_marker=marker in response.text,decision=decision)
        except requests.RequestException as error:
            sources[name] = dict(url=url,error=str(error))
    save(ROOT/"audit"/f"{stamp}.json",report)
    print("DATA AUDIT",json.dumps(report),flush=True)


def shape_metrics(model, rows, artifact=None):
    scored=[]
    for case in rows:
        with np.load(case["path"],allow_pickle=False) as d:
            first=d["hu"].clip(LOW,HIGH)
            actual=d["later"].clip(LOW,HIGH)
            cover=d["covered"]
            lung=d["lung"] & cover
            geometry=[d[k] for k in ("spacing_xyz","origin_xyz","direction_xyz")]
        prediction=forecast(model,first,model.patch,DEVICE)
        volumes=dict(copy=first,forecast=prediction,actual=actual)
        masks={}
        for key,volume in volumes.items():
            try:
                masks[key]=lung_mask(volume)
            except ValueError:
                continue
        spacing=geometry[0][::-1]
        interior=ndimage.binary_erosion(cover)
        target=surface_points(masks["actual"],interior,spacing) if "actual" in masks else np.empty((0,3))
        tree=cKDTree(target)
        row={"patient_id":case["patient_id"]}
        for key in ("copy","forecast"):
            row[key]=dict(hu=float(np.abs(volumes[key][lung]-actual[lung]).mean()))
            if key in masks and len(target):
                try:
                    row[key].update(compare_surfaces(masks[key],masks["actual"],cover,interior,spacing,target,tree))
                except ValueError:
                    pass
        scored.append(row)
        if artifact is not None and len(masks)==3:
            shape_assets(artifact,volumes,masks,geometry)
            artifact=None
    return scored


def shape_summary(rows):
    report={}
    for key in ("hu","mean_surface_mm","dice","hd95_mm"):
        common=[r for r in rows if all(key in r[n] for n in ("copy","forecast"))]
        if common:
            comparison={n:float(np.mean([r[n][key] for r in common])) for n in ("copy","forecast")}
            direction=-1 if key=="dice" else 1
            report[key]=comparison|{"paired":paired([direction*(r["copy"][key]-r["forecast"][key])
                                                      for r in common]),"excluded":len(rows)-len(common)}
    return report


def run_shape(protocol, deadline):
    directory=ROOT/"shape"
    directory.mkdir(exist_ok=True)
    if (directory/"final.json").exists():
        return read(directory/"final.json")
    rows=protocol["shape"]
    initial=load_model(PRIOR,DEVICE)
    smoke=shape_metrics(initial,rows["val"][:1])
    if not shape_summary(smoke).get("hu"):
        raise ValueError("Shape smoke produced no HU score")
    baseline=shape_metrics(initial,rows["val"])
    save(directory/"baseline.json",{"summary":shape_summary(baseline),"patients":baseline})
    training=[]
    for case in rows["train"]:
        data=load_case(case)
        try:
            target=lung_mask(data[1].clip(LOW,HIGH))
        except ValueError:
            continue
        edges=ndimage.binary_dilation(target) & ~ndimage.binary_erosion(target)
        training.append((data,np.where(edges,np.where(target,1,-1),0).astype(np.int8)))
    if not training:
        raise ValueError("No usable training masks")
    winner=None
    misses=0
    initial_surface=shape_summary(baseline)["mean_surface_mm"]["forecast"]
    for steps in (60,180,360):
        if misses==3 or time.monotonic()>=deadline:
            break
        out=directory/f"surface-{steps}"
        out.mkdir(exist_ok=True)
        if (out/"metrics.json").exists():
            result=read(out/"metrics.json")
        else:
            started=time.monotonic()
            configure(SEED,DEVICE)
            torch.cuda.reset_peak_memory_stats()
            rng=np.random.default_rng(SEED)
            model=load_model(PRIOR,DEVICE).train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5)
            config=dict(seed=SEED,steps=steps,objective="surface",learning_rate=5e-5,
                        checkpoint=str(PRIOR),train=len(training),validation=len(rows["val"]))
            save(out/"config.json",config)
            for step in range(steps):
                if time.monotonic()>=deadline:
                    break
                data,boundary=training[rng.integers(len(training))]
                optimizer.zero_grad(set_to_none=True)
                loss=training_loss(model,sample(data,model.patch,rng,DEVICE,boundary),"surface")
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite shape training loss")
                loss.backward()
                optimizer.step()
            if step+1 != steps:
                break
            model.eval()
            evaluated=shape_metrics(model,rows["val"],out)
            keep=torch.load(PRIOR,map_location="cpu",weights_only=True)
            torch.save(dict(width=keep["width"],patch=model.patch,state=model.state_dict()),out/"checkpoint.pt")
            result=dict(config=config,summary=shape_summary(evaluated),patients=evaluated,
                        checkpoint=str(out/"checkpoint.pt"),seconds=time.monotonic()-started,
                        peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
            save(out/"metrics.json",result)
        scores=result["summary"]
        hu,surface=scores["hu"],scores["mean_surface_mm"]
        guard=hu["forecast"]<=.90*hu["copy"] and hu["paired"]["wins"]>=.80*len(rows["val"])
        reference=winner["summary"]["mean_surface_mm"]["forecast"] if winner else initial_surface
        if guard and surface["forecast"]<reference:
            winner,misses=result,0
        else:
            misses+=1
        print(f"SHAPE {steps} steps: surface {surface['forecast']:.3f} vs copy {surface['copy']:.3f} mm; HU gate {guard}",flush=True)
        if winner is result and surface["forecast"]<=surface["copy"]:
            break
    output=dict(baseline=shape_summary(baseline),selected=winner,objective="automatic-mask development evaluation")
    save(directory/"final.json",output)
    return output


def run_growth(protocol,deadline):
    directory=ROOT/"growth"
    directory.mkdir(exist_ok=True)
    if (directory/"final.json").exists():
        return read(directory/"final.json")
    data={"train":[],"val":[]}
    excluded=Counter()
    for case,annotations in links(protocol["growth"]):
        try:
            first,second=(native_box(s,a)[1] for s,a in zip(case["scans"],annotations))
        except (ValueError,RuntimeError,AttributeError,OSError):
            excluded[case["split"]]+=1
            continue
        data[case["split"]].append((str(case["patient_id"]),first,second-first))
    _, span, change=zip(*data["train"])
    center,scale=float(np.mean(span)),float(np.std(span)) or 1.
    x=torch.tensor((np.asarray(span)-center)/scale,dtype=torch.float32,device=DEVICE)[:,None]
    y=torch.tensor(change,dtype=torch.float32,device=DEVICE)
    candidates=[]
    for weight in (1.,2.,4.):
        if time.monotonic()>=deadline:
            break
        out=directory/f"change-weight-{int(weight)}"
        out.mkdir(exist_ok=True)
        if (out/"metrics.json").exists():
            result=read(out/"metrics.json")
        else:
            configure(SEED,DEVICE)
            started=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            model=torch.nn.Linear(1,1).to(DEVICE)
            with torch.no_grad():
                model.weight.zero_()
                model.bias.zero_()
            importance=torch.where(y.abs()>=2,weight,1.)
            opt=torch.optim.AdamW(model.parameters(),lr=.02)
            for step in range(301):
                if time.monotonic()>=deadline:
                    break
                opt.zero_grad()
                error=(model(x).flatten()-y).abs()
                loss=(error*importance).sum()/importance.sum()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite growth training loss")
                loss.backward()
                opt.step()
            if step!=300:
                break
            with torch.inference_mode():
                z=torch.tensor([(v-center)/scale for _,v,_ in data["val"]],device=DEVICE)[:,None]
                predictions=model(z).flatten().tolist()
            rows=[dict(patient_id=pid,actual=d,predicted=p,error=abs(p-d),zero=abs(d))
                  for (pid,_,d),p in zip(data["val"],predictions,strict=True)]
            config=dict(seed=SEED,steps=301,change_weight=weight,change_cutoff_mm=2,
                        feature="baseline native axial box span",center=center,scale=scale)
            save(out/"config.json",config)
            torch.save(model.state_dict(),out/"checkpoint.pt")
            result=dict(config=config,checkpoint=str(out/"checkpoint.pt"),train=len(data["train"]),
                        validation=len(rows),exclusions=excluded,mae=float(np.mean([r["error"] for r in rows])),
                        zero_mae=float(np.mean([r["zero"] for r in rows])),
                        paired=paired([r["zero"]-r["error"] for r in rows]),patients=rows,
                        seconds=time.monotonic()-started,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)
            save(out/"metrics.json",result)
        candidates.append(result)
        print(f"GROWTH weight {weight:g}: size model {result['mae']:.3f} vs zero {result['zero_mae']:.3f} mm",flush=True)
    best=min(candidates,key=lambda c:c["mae"]) if candidates else None
    labels={k:dict(grew=sum(d>=2 for _,_,d in v),shrank=sum(d<=-2 for _,_,d in v)) for k,v in data.items()}
    output=dict(best=best,counts_ge_2mm=labels,kind="direct size model using a known baseline box",
                frozen_detector_reference=read(Path("reports/target-cycle/growth/metrics.json"))["summary"])
    save(directory/"final.json",output)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    (ROOT/"audit").mkdir(exist_ok=True)
    protocol=freeze()
    if args.audit_only:
        audit(protocol)
        return
    budget=ROOT/"budget.json"
    if not budget.exists():
        save(budget,{"ends_epoch":time.time()+8*3600})
    remaining=max(0,read(budget)["ends_epoch"]-time.time())
    deadline=time.monotonic()+remaining
    stop=Event()

    def hourly():
        while not stop.wait(3600):
            audit(protocol)

    audit(protocol)
    worker=Thread(target=hourly,daemon=True)
    worker.start()
    final={}
    try:
        for name,run in (("shape",run_shape),("growth",run_growth)):
            if time.monotonic()>=deadline:
                break
            try:
                final[name]=run(protocol,deadline)
            except (ValueError,RuntimeError,OSError,KeyError) as error:
                final[name]={"error":str(error)}
                print(f"{name} failed: {error}",flush=True)
            save(ROOT/"progress.json",final)
        final["incident"]=read(Path("reports/target-cycle/incident-label-audit.json"))
        save(ROOT/"final.json",final)
    finally:
        stop.set()


if __name__=="__main__":
    main()
