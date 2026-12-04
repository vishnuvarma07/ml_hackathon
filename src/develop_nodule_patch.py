"""Train and compare local forecasts on expanded development data."""
import json
from pathlib import Path
import time

from src.audit_nlstx import links, native_box
from src.model import load_model
from src.nodule_experiment_loop import detector_check, train, validation, write
from src.train_nodule_patch import DEVICE, prepare


def main():
    root = Path("data/manifests")
    out = Path("reports/nodule-development")
    output = out/"experiments"
    output.mkdir()
    deadline = time.monotonic()+4*3600
    frozen = json.loads(Path("reports/nodule-experiment-loop/frozen-split.json").read_text())
    extra = json.loads((root/"nlstx-development-processed.json").read_text())
    source = frozen["train"]+frozen["val"]+extra
    patients = {str(r["patient_id"]) for r in source}
    if len(patients)!=len(source) or any(r["split"] not in ("train","val") for r in source):
        raise ValueError("Development patients must be unique and train or validation only")
    for path in root.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data,list) and any(isinstance(r,dict) and r.get("split")=="test"
                                         and str(r["patient_id"]) in patients for r in data):
            raise ValueError(f"Development roster overlaps test patients in {path.name}")
    write(output/"frozen-roster.json", source)
    prior = load_model(Path("models/cohort150.pt"),DEVICE)
    cohorts = {"train":[],"val":[]}
    exclusions = []
    ready = [r for r in source if r["preprocessing_status"]=="ready"]
    for i,(case, annotations) in enumerate(links(ready),1):
        try:
            native_box(case["scans"][1],annotations[1])
            patch = prepare(case,annotations,prior)
            cohorts[case["split"]].append((str(case["patient_id"]),patch,(case,annotations)))
        except (ValueError, RuntimeError, OSError) as error:
            exclusions.append({"index":i,"split":case["split"],"error":str(error)})
        if i%5==0:
            print(f"Prepared {i} linked pairs",flush=True)
    train_rows,val_rows = cohorts["train"],cohorts["val"]
    if not train_rows or not val_rows:
        raise ValueError("Training and validation patches are both required")
    previous = load_model(Path("reports/nodule-experiment-loop/larger-edge-loss/checkpoint.pt"),DEVICE)
    existing, _, predictions = validation(previous,val_rows)
    best_scores, best_predictions = existing,predictions
    best_checkpoint = "reports/nodule-experiment-loop/larger-edge-loss/checkpoint.pt"
    fixed = dict(seed=42,steps=600,spacing_mm=1,roi_radius_mm=10,width=16,warm=True,
                 lr=1e-4,weight=8.,edge=.2)
    trials = [("expanded",{}, "More independent labeled training patients"),
              ("longer",{"steps":1800},"More optimization steps on the same data"),
              ("less-edge-loss",{"edge":.05},"Reduce the edge penalty"),
              ("stronger-region-weight",{"weight":16.},"Increase the weight on the lesion region")]
    results, no_gain = [], 0
    for name,changes,reason in trials:
        if no_gain>=3 or time.monotonic()>=deadline:
            break
        report,predictions = train(fixed|changes|{"rationale":reason},train_rows,val_rows,output/name,deadline)
        results.append(report)
        if report["region_mae_hu"]["patch"]<best_scores["patch"]:
            best_scores, best_predictions = report["region_mae_hu"], predictions
            best_checkpoint, no_gain = report["checkpoint"], 0
        else:
            no_gain += 1
        write(output/"progress.json",dict(results=results,best_checkpoint=best_checkpoint,best_scores=best_scores))
    visibility = detector_check(val_rows,best_predictions)
    write(output/"final.json",dict(training_patients=len(train_rows),validation_patients=len(val_rows),
          patch_exclusions=exclusions,previous_candidate=existing,results=results,
          best_checkpoint=best_checkpoint,best_scores=best_scores,localized_detector=visibility))
    print("Best local forecast",best_scores,"Detector",visibility,flush=True)


if __name__=="__main__":
    main()
