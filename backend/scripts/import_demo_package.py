"""Import a case folder written by Kai's `python -m src.package_demo --output <dir>`.

Run from the repo root on the machine that holds the data:

    python backend/scripts/import_demo_package.py --package <dir>/typical --case-id typical \
        --label "Held-out case: typical result"
    python backend/scripts/import_demo_package.py --package <dir>/failure --case-id failure \
        --label "Held-out case: weakest result"

A package folder holds earlier.npz, forecast.npz, actual.npz (key `hu`, clipped HU, full
earlier grid), coverage.npz (`covered`, `lung`), earlier.ply / forecast.ply / actual.ply
(lung surfaces, LPS mm) and metrics.json (copy and forecast lung MAE for this patient,
recomputed and checked against the archived benchmark by package_demo, plus the
checkpoint SHA-256). Files are copied; nothing is recomputed here.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cases import CASE_ID, read_ply_header  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.volumes import read_npz  # noqa: E402

VOLUMES = ("earlier.npz", "forecast.npz", "actual.npz", "coverage.npz")
MESHES = ("earlier.ply", "forecast.ply", "actual.ply")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True, help="One case folder from src.package_demo")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkpoint-name", default="cohort150.pt",
                        help="Checkpoint file name shown in the UI (package_demo uses models/cohort150.pt)")
    parser.add_argument("--source", default="src.package_demo (cohort1000-run/prior benchmark)",
                        help="Where the per-case metrics come from, shown in the UI")
    args = parser.parse_args()
    if not CASE_ID.match(args.case_id):
        parser.error("case-id: letters, digits, '-' and '_' only")
    missing = [name for name in (*VOLUMES, "metrics.json") if not (args.package / name).is_file()]
    if missing:
        parser.error(f"{args.package} is missing {missing}; is it a src.package_demo case folder?")

    folder = load_settings().data_dir / "cases" / args.case_id
    folder.mkdir(parents=True, exist_ok=True)
    for name in (*VOLUMES, *MESHES, "metrics.json", "comparison.png"):
        if (args.package / name).is_file():
            shutil.copyfile(args.package / name, folder / name)
    for name in ("earlier.npz", "forecast.npz", "actual.npz"):
        read_npz(folder / name, "hu")              # validates geometry
    read_npz(folder / "coverage.npz", "covered")
    read_npz(folder / "coverage.npz", "lung")

    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    meshes = {}
    for kind, name in (("earlier", "earlier.ply"), ("predicted", "forecast.ply"), ("actual", "actual.ply")):
        if (folder / name).is_file():
            read_ply_header(folder / name)
            meshes[kind] = {"file": name}
    manifest = {
        "contract_version": 1,
        "label": args.label,
        "synthetic": False,
        "description": ("NLST held-out test patient packaged by src.package_demo. Follow-up rigidly aligned to "
                        "the earlier 2 mm grid. Research prototype, not for clinical use."),
        "volumes": {
            "earlier": {"file": "earlier.npz", "key": "hu"},
            "actual": {"file": "actual.npz", "key": "hu"},
            "predicted": {"file": "forecast.npz", "key": "hu",
                          "provenance": {"checkpoint": args.checkpoint_name,
                                         "checkpoint_sha256": metrics.get("checkpoint_sha256")}},
        },
        "masks": {"lung": {"file": "coverage.npz", "key": "lung"},
                  "covered": {"file": "coverage.npz", "key": "covered"}},
        "meshes": meshes,
        "measured_metrics": {
            "source": args.source,
            "checkpoint": args.checkpoint_name,
            "case": {"baseline_lung_mae_hu": float(metrics["copy_lung_mae_hu"]),
                     "model_lung_mae_hu": float(metrics["forecast_lung_mae_hu"])},
            "cohort": {},
        },
    }
    (folder / "case.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Imported {args.case_id} into {folder} ({len(meshes)} lung surfaces)")


if __name__ == "__main__":
    main()
