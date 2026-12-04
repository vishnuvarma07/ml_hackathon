"""Compare the frozen image forecasts and fitted scalar model on development cases."""
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from src import target_cycle
from src.audit_nlstx import links, native_box
from src.model import configure, load_model
from src.target_training_loop import ROOT, SEED
from src.target_cycle import paired, read, save
from src.train_nodule_patch import DEVICE


def main():
    started=time.monotonic()
    protocol=read(ROOT/"protocol.json")
    cases=[r for r in protocol["growth"] if r["split"]=="val"]
    directory=ROOT/"growth"
    manifest=directory/"image-comparison-roster.json"
    audit=directory/"image-comparison-labels.json"
    image_results=ROOT/"growth-image-comparison/growth/metrics.json"
    if image_results.exists():
        combine(directory,image_results,started)
        return
    ready=[]
    labels=[]
    failures=Counter()
    for i,(case,annotations) in enumerate(links(cases),1):
        try:
            earlier,later=[native_box(s,a) for s,a in zip(case["scans"],annotations)]
        except (RuntimeError,ValueError,AttributeError,OSError):
            failures["native_label_failed"]+=1
            continue
        ready.append(case)
        labels.append(dict(case=i,patient_id=case["patient_id"],status="verified",
                           t0_center_lps=earlier[0].tolist(),t1_center_lps=later[0].tolist(),
                           t0_box_span_mm=earlier[1],delta_mm=later[1]-earlier[1]))
    save(manifest,ready)
    save(audit,{"links":labels,"failures":failures})
    configure(SEED,DEVICE)
    torch.cuda.reset_peak_memory_stats()
    target_cycle.ROOT=ROOT/"growth-image-comparison"
    target_cycle.ROOT.mkdir(exist_ok=True)
    target_cycle.GROWTH_MANIFEST=manifest
    target_cycle.GROWTH_LABELS=audit
    model=load_model(target_cycle.PRIOR,DEVICE)
    target_cycle.growth(model)
    combine(directory,image_results,started)


def combine(directory,image_results,started):
    result=read(image_results)
    fixed=read(directory/"final.json")["best"]
    scalar={r["patient_id"]:r["error"] for r in fixed["patients"]} if fixed else {}
    rows=[r for r in result["patients"] if r["patient_id"] in scalar
          and {"current","patch","actual"}<=r.get("errors",{}).keys()]
    means=None
    if rows:
        means={key:float(np.mean([r["errors"][key] for r in rows]))
               for key in ("current","patch","actual")}
        means.update(zero=float(np.mean([abs(r["observed"]) for r in rows])),
                     scalar=float(np.mean([scalar[r["patient_id"]] for r in rows])))
    save(image_results.parents[1]/"comparison.json",dict(common=len(rows),mae_mm=means,
          per_patient=[dict(patient_id=r["patient_id"],errors=r["errors"],
                            zero=abs(r["observed"]),scalar=scalar[r["patient_id"]]) for r in rows],
          patch_gain_vs_zero=paired([abs(r["observed"])-r["errors"]["patch"] for r in rows]),
          summary_seconds=time.monotonic()-started,
          scalar_selection="selected on the same development cohort; exploratory"))


if __name__=="__main__":
    main()
