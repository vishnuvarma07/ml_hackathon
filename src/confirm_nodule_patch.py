"""Compare frozen baseline-nodule forecasts on a separate patient cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.audit_nlstx import links
from src.model import configure, load_model
from src.nodule_experiment_loop import detector_check, validation, write
from src.train_nodule_patch import DEVICE, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = json.loads(args.manifest.read_text())
    if any(row["split"] != "test" for row in raw):
        raise ValueError("Confirmation requires a test-only cohort")
    configure(42, DEVICE)
    prior_path = Path("models/cohort150.pt")
    prior = load_model(prior_path, DEVICE)
    model = load_model(args.checkpoint, DEVICE)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/"evaluation-config.json", {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (args.manifest, prior_path, args.checkpoint)
    })
    audit_path = args.output/"native-audit"/"metrics.json"
    verified = None
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        verified = {str(row["patient_id"]) for row in audit["links"] if row["status"]=="verified"}
    pairs = links([row for row in raw if row["preprocessing_status"]=="ready"
                   and (verified is None or str(row["patient_id"]) in verified)])
    rows, exclusions = [], []
    for i, (case, annotations) in enumerate(pairs, 1):
        try:
            # Request the existing full-volume reference forecast from the patch
            # preparation routine. The on-disk test split remains authoritative.
            data = prepare(case | {"split":"val"}, annotations, prior)
            rows.append((str(case["patient_id"]), data, (case, annotations)))
        except (ValueError, RuntimeError, OSError):
            exclusions.append(i)
        if i % 5 == 0 or i == len(pairs):
            print(f"Prepared confirmation pairs {i}/{len(pairs)}", flush=True)
    means, details, predictions = validation(model, rows)
    differences = np.asarray([r["cohort150"]-r["patch"] for r in details])
    indices = np.random.default_rng(42).integers(len(rows), size=(10000,len(rows)))
    scores = dict(planned=len(raw), linked_and_qc_ready=len(pairs), scored=len(rows),
                  excluded_patch_indices=exclusions, region_mae_hu=means,
                  current_minus_candidate_hu_ci95=np.percentile(differences[indices].mean(axis=1),[2.5,97.5]).tolist(),
                  wins_ties_losses=[int((differences>0).sum()),int((differences==0).sum()),int((differences<0).sum())])
    write(args.output/"image-error.json", scores | {"patient_scores":details})
    print(json.dumps(scores), flush=True)
    visibility = detector_check(rows, predictions)
    write(args.output/"result.json", scores | {"localized_detector":visibility})
    print(json.dumps(visibility), flush=True)


if __name__ == "__main__":
    main()
