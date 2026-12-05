"""Replay the fixed half-size-change estimate on a separate development set."""
from pathlib import Path
from time import monotonic

import numpy as np

from src.target_cycle import paired, read, save


def main():
    started = monotonic()
    source = Path("reports/target-training-loop/growth-image-comparison/growth/metrics.json")
    prior = Path("reports/labeled-data-pilot/nlstx/growth/metrics.json")
    data = read(source)
    prior_ids = {str(row["patient_id"]) for row in read(prior)["patients"]}
    output = Path("reports/next-validation")
    save(output / "growth-protocol.json", dict(source=str(source), exclusions=str(prior),
        fraction=0.5, endpoint="Absolute annual size-change error on common measurable development cases"))
    rows, overlaps = [], 0
    for row in data["patients"]:
        if str(row["patient_id"]) in prior_ids:
            overlaps += 1
            continue
        sizes = row["matched"]
        if any(sizes.get(name) is None for name in ("current", "patch", "actual", "earlier")):
            continue
        truth = row["observed"]
        changes = {name: sizes[name] - sizes["earlier"] for name in ("current", "patch", "actual")}
        changes.update(half_patch=0.5 * changes["patch"], zero=0.)
        errors = {name: abs(change - truth) for name, change in changes.items()}
        if any(not np.isclose(errors[name], row["errors"][name]) for name in ("current", "patch", "actual")):
            raise ValueError("Archived paired measurement failed to reproduce")
        rows.append(dict(patient_id=row["patient_id"], errors=errors))
    means = ({name: float(np.mean([row["errors"][name] for row in rows])) for name in rows[0]["errors"]}
             if rows else {})
    aggregate = dict(archived_eligible=data["eligible"], excluded_prior_overlap=overlaps, common=len(rows), mae_mm=means,
                     archived_coverage={k:{m:v[m] for m in ("detected","missed","measurable")}
                                        for k,v in data["summary"].items()},
                     paired_vs_zero=paired([row["errors"]["zero"]-row["errors"]["half_patch"] for row in rows]),
                     seconds=monotonic()-started)
    save(output / "growth-patients.local.json", rows)
    save(output / "growth-aggregate.json", aggregate)
    print(aggregate, flush=True)


if __name__ == "__main__":
    main()
