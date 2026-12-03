"""Import one of Kai's processed held-out cases into demo_data/cases/<case-id>/.

Run from backend/ on the machine that holds the data:

    python scripts/import_case.py \
        --processed D:/LungTwin/data/processed/<series>.npz \
        --case-id heldout-01 --label "Held-out case 1" \
        [--forecast forecast.npz --checkpoint models/cohort150.pt] \
        [--metrics reports/cohort150/metrics.json --patient-id <NLST id>]

--processed  NPZ written by src.preprocess (hu, later, lung, covered + geometry).
--forecast   NPZ written by `python -m src.model ... --checkpoint` (full grid or crop).
--metrics    metrics.json written by src.evaluate. The patient's row and the cohort
             means are copied as *measured* values. The patient ID is used only for the
             lookup and is never written to the case.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cases import CASE_ID  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.volumes import read_npz  # noqa: E402

REQUIRED = ("hu", "later", "lung", "covered", "spacing_xyz", "origin_xyz", "direction_xyz")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_block(row_or_macro: dict) -> dict:
    keys = ("baseline_lung_mae_hu", "model_lung_mae_hu", "baseline_overlap_mae_hu", "model_overlap_mae_hu")
    return {k: float(row_or_macro[k]) for k in keys if k in row_or_macro}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint that produced --forecast and --metrics")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--patient-id")
    parser.add_argument("--synthetic", action="store_true",
                        help="Mark the case as synthetic test data (e.g. Kai's smoke fixture)")
    args = parser.parse_args()
    if not CASE_ID.match(args.case_id):
        parser.error("case-id: letters, digits, '-' and '_' only")
    if bool(args.metrics) != bool(args.patient_id):
        parser.error("--metrics and --patient-id must be used together")
    with np.load(args.processed, allow_pickle=False) as npz:
        missing = [k for k in REQUIRED if k not in npz.files]
    if missing:
        parser.error(f"{args.processed.name} is missing {missing}; is it a src.preprocess output?")

    folder = load_settings().data_dir / "cases" / args.case_id
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.processed, folder / "case.npz")
    read_npz(folder / "case.npz", "hu")   # validates geometry
    checkpoint = args.checkpoint.name if args.checkpoint else None
    manifest = {
        "contract_version": 1,
        "label": args.label,
        "synthetic": args.synthetic,
        "description": "SYNTHETIC test fixture. Not patient data." if args.synthetic else ("NLST held-out case. Follow-up rigidly aligned to the earlier 2 mm grid by "
                        "src.preprocess. Research prototype, not for clinical use."),
        "volumes": {"earlier": {"file": "case.npz", "key": "hu"},
                    "actual": {"file": "case.npz", "key": "later"}},
        "masks": {"lung": {"file": "case.npz", "key": "lung"},
                  "covered": {"file": "case.npz", "key": "covered"}},
        "measured_metrics": None,
    }
    if args.forecast:
        shutil.copyfile(args.forecast, folder / "forecast.npz")
        read_npz(folder / "forecast.npz", "hu")
        manifest["volumes"]["predicted"] = {
            "file": "forecast.npz", "key": "hu",
            "provenance": {"checkpoint": checkpoint,
                           "checkpoint_sha256": sha256(args.checkpoint) if args.checkpoint else None}}
    if args.metrics:
        report = json.loads(args.metrics.read_text(encoding="utf-8"))
        source = "/".join(args.metrics.parts[-3:])   # e.g. reports/cohort150/metrics.json
        rows = [r for r in report["patients"] if str(r["patient_id"]) == str(args.patient_id)]
        if len(rows) != 1:
            parser.error("patient-id not found exactly once in the metrics file")
        manifest["measured_metrics"] = {
            "source": source, "checkpoint": checkpoint,
            "case": metric_block(rows[0]),
            "cohort": {"patients": len(report["patients"]), **metric_block(report["metrics"])},
        }
        cohort = folder.parent.parent / "metrics" / "cohort.json"
        cohort.parent.mkdir(parents=True, exist_ok=True)
        cohort.write_text(json.dumps({"source": source, "checkpoint": checkpoint,
                                      **manifest["measured_metrics"]["cohort"]}, indent=2), encoding="utf-8")
    (folder / "case.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Imported {args.case_id} into {folder}")


if __name__ == "__main__":
    main()
