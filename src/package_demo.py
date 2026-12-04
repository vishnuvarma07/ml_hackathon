"""Build two local demo cases using the saved annual benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from src.evaluate import visual
from src.mesh import write_mesh
from src.model import forecast, load_model
from src.preprocess import HIGH, LOW, lung_mask
from src.train import cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = Path("models/cohort150.pt")
    report = json.loads(Path("reports/cohort1000-run/prior/metrics.json").read_text())
    rows = report["patients"]
    gains = [r["baseline_lung_mae_hu"] - r["model_lung_mae_hu"] for r in rows]
    median_gain = statistics.median(gains)
    choices = {"typical": min(range(len(rows)), key=lambda i: abs(gains[i] - median_gain)),
               "failure": min(range(len(rows)), key=gains.__getitem__)}
    manifest = {r["patient_id"]: r for r in cases(Path("data/manifests/cohort1000-processed.json"), "test")}
    device = torch.device("cuda")
    model = load_model(checkpoint, device)
    for name, index in choices.items():
        row = rows[index]
        directory = args.output / name
        directory.mkdir(parents=True, exist_ok=True)
        with np.load(manifest[row["patient_id"]]["path"], allow_pickle=False) as data:
            grid = {key: data[key] for key in ("spacing_xyz", "origin_xyz", "direction_xyz")}
            earlier = data["hu"].clip(LOW, HIGH)
            actual = data["later"].clip(LOW, HIGH)
            prediction = forecast(model, earlier, model.patch, device)
            covered = data["covered"]
            lung = data["lung"] & covered
        baseline_mae = float(np.abs(earlier[lung] - actual[lung]).mean())
        model_mae = float(np.abs(prediction[lung] - actual[lung]).mean())
        if not np.allclose([baseline_mae, model_mae],
                           [row["baseline_lung_mae_hu"], row["model_lung_mae_hu"]], atol=0.05):
            raise ValueError("Recomputed metrics disagree with the archived benchmark")
        meshes = {}
        for label, hu in (("earlier", earlier), ("forecast", prediction), ("actual", actual)):
            if hu.shape != earlier.shape or not np.isfinite(hu).all():
                raise ValueError(f"Invalid demo volume: {label}")
            np.savez_compressed(directory / f"{label}.npz", hu=hu, **grid)
            meshes[label] = write_mesh(directory / f"{label}.ply", lung_mask(hu), **grid)
        np.savez_compressed(directory / "coverage.npz", covered=covered, lung=lung, **grid)
        visual(directory / "comparison.png", earlier, actual, earlier, prediction, lung, covered)
        (directory / "metrics.json").write_text(json.dumps({
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "copy_lung_mae_hu": baseline_mae, "forecast_lung_mae_hu": model_mae,
            "automatic_mask_geometry": row.get("geometry"), "mesh_vertex_face_counts": meshes,
        }, indent=2))
        print(f"{name}: copy {baseline_mae:.2f} HU, forecast {model_mae:.2f} HU; verified three meshes")


if __name__ == "__main__":
    main()
