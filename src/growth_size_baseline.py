"""Test a baseline-size model for annual change using development labels."""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

from src.audit_nlstx import links, native_box
from src.target_cycle import paired, save


def main():
    started = time.monotonic()
    roster = Path("reports/nodule-development/experiments/frozen-roster.json")
    rows = json.loads(roster.read_text(encoding="utf-8"))
    if any(r["split"] not in ("train","val") for r in rows):
        raise ValueError("The growth regression requires a development-only split")
    data = {"train":[],"val":[]}
    exclusions = Counter()
    for case, annotations in links([r for r in rows if r["preprocessing_status"]=="ready"]):
        try:
            first, later = (native_box(scan,annotation)[1] for scan,annotation in zip(case["scans"],annotations))
        except (RuntimeError,ValueError,AttributeError,OSError):
            exclusions[case["split"]]+=1
            continue
        data[case["split"]].append((str(case["patient_id"]),first,later-first))
    _, x, y = zip(*data["train"])
    scale = float(np.std(x)) or 1.
    center = float(np.mean(x))
    design = np.column_stack((np.ones(len(x)), (np.asarray(x)-center)/scale))
    eye = np.eye(len(x))
    objective = np.r_[0.,0.,np.ones(len(x))]
    inequalities = np.vstack((np.column_stack((design,-eye)),np.column_stack((-design,-eye))))
    fit = linprog(objective,A_ub=inequalities,b_ub=np.r_[y,-np.asarray(y)],
                  bounds=[(None,None)]*2+[(0,None)]*len(x),method="highs")
    if not fit.success:
        raise RuntimeError(fit.message)
    intercept, slope = fit.x[:2].tolist()
    results = []
    for pid,span,delta in data["val"]:
        predicted = intercept+slope*(span-center)/scale
        results.append(dict(patient_id=pid,forecast_mm=predicted,actual_mm=delta,
                            error_mm=abs(predicted-delta),zero_error_mm=abs(delta)))
    summary = dict(train=len(x),validation=len(results),exclusions=exclusions,
                   coefficients=dict(intercept=intercept,slope=slope,center=center,scale=scale),
                   mae_mm=float(np.mean([r["error_mm"] for r in results])),
                   zero_mae_mm=float(np.mean([r["zero_error_mm"] for r in results])),
                   paired=paired([r["zero_error_mm"]-r["error_mm"] for r in results]),
                   seconds=time.monotonic()-started)
    save(Path("reports/target-cycle/growth/size-regression.json"),summary|{"patients":results})
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
