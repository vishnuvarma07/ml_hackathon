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

Optional anatomy layers: put a layers.json in the package folder (or pass --layers):

    {"coordinate_frame": "LPS_mm", "case": "typical",
     "layers": [
       {"role": "earlier", "layer": "airways", "file": "earlier_airways.ply",
        "segmentation": "automatic airway mask (method, version)"},
       {"role": "predicted", "layer": "airways", "file": "forecast_airways.ply",
        "segmentation": "...", "forecast_revision": "<checkpoint sha256 or run id>"},
       {"role": "predicted", "layer": "pulmonary_vessels", "file": "earlier_vessels.ply",
        "segmentation": "...", "derived_from": "earlier"},
       {"role": "earlier", "layer": "nodule_markers", "file": "nodules.json",
        "segmentation": "reviewed annotation (source)"}]}

role: earlier | predicted | actual. layer: lung_surface, airways, pulmonary_vessels,
nodule_markers, ribs_spine. Meshes are binary PLY in LPS mm (src.mesh format); markers are
JSON {"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [x, y, z], "label": "..."}]}.
A predicted-role layer needs forecast_revision, unless derived_from is "earlier"
(shown as a "Baseline reference", never as forecast anatomy).
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cases import CASE_ID, LAYERS, MESH_KINDS, read_ply_header, read_points  # noqa: E402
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
    parser.add_argument("--layers", type=Path, help="Layer catalog JSON (default: <package>/layers.json if present)")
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
    layers = import_layers(parser, args, folder)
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
        "layers": layers,
        "measured_metrics": {
            "source": args.source,
            "checkpoint": args.checkpoint_name,
            "case": {"baseline_lung_mae_hu": float(metrics["copy_lung_mae_hu"]),
                     "model_lung_mae_hu": float(metrics["forecast_lung_mae_hu"])},
            "cohort": {},
        },
    }
    (folder / "case.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    count = sum(len(v) for v in layers.values())
    print(f"Imported {args.case_id} into {folder} ({len(meshes)} lung surfaces, {count} anatomy layers)")


def import_layers(parser, args, folder: Path) -> dict:
    catalog_path = args.layers or (args.package / "layers.json")
    if not catalog_path.is_file():
        if args.layers:
            parser.error(f"{catalog_path} not found")
        return {}
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if catalog.get("coordinate_frame") != "LPS_mm":
        parser.error("layers.json must declare coordinate_frame LPS_mm")
    if catalog.get("case") not in (None, args.case_id, args.package.name):
        parser.error(f"layers.json is for case '{catalog.get('case')}', not '{args.case_id}'")
    base = catalog_path.parent.resolve()
    layers: dict = {}
    (folder / "layers").mkdir(exist_ok=True)
    for entry in catalog.get("layers", []):
        role, layer = entry.get("role"), entry.get("layer")
        if role not in MESH_KINDS or layer not in LAYERS:
            parser.error(f"Unsupported layer entry {role}/{layer}")
        if not entry.get("segmentation"):
            parser.error(f"{role}/{layer}: 'segmentation' (how it was made) is required")
        derived = entry.get("derived_from")
        if role == "predicted" and derived != "earlier" and not entry.get("forecast_revision"):
            parser.error(f"predicted/{layer}: needs forecast_revision, or derived_from 'earlier'")
        source = (base / entry["file"]).resolve()
        if base not in source.parents or not source.is_file():
            parser.error(f"{role}/{layer}: file must exist inside {base}")
        target = folder / "layers" / f"{role}_{layer}{source.suffix.lower()}"
        shutil.copyfile(source, target)
        geometry = LAYERS[layer][1]
        read_points(target) if geometry == "points" else read_ply_header(target)
        ref = {"file": f"layers/{target.name}", "segmentation": entry["segmentation"]}
        for key in ("label", "forecast_revision", "derived_from", "note"):
            if entry.get(key):
                ref[key] = entry[key]
        layers.setdefault(role, {})[layer] = ref
    return layers


if __name__ == "__main__":
    main()
