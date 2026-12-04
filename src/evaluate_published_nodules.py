"""Pilot forecast error around TCIA's reviewed newly visible lesion points."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pydicom
import requests
import SimpleITK as sitk
import torch

from src.model import forecast, load_model
from src.preprocess import LOW, HIGH

BASE = "https://www.cancerimagingarchive.net/wp-content/uploads/NLST-New-lesion-LongCT_"
WORKBOOK_DIGESTS = {
    "pointannotations_all_dicomslices_pnl": "75c99c910618735b1f5033ae98fe4a71b68c0064ce2fc41db17ecac43710bd6a",
    "regpairs_all": "89b869247c641c7919d19d70a8e887f08189f0c440a76c6d8970f08953d0aed0",
}
RADIUS = 10.0


def workbook(name):
    response = requests.get(f"{BASE}{name}.xlsx", timeout=30)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != WORKBOOK_DIGESTS[name]:
        raise ValueError(f"Published workbook {name} changed. Verify the new labels before scoring.")
    book = openpyxl.load_workbook(io.BytesIO(response.content), read_only=True, data_only=True)
    try:
        rows = book.worksheets[1].values
        headings = next(rows)
        return [dict(zip(headings, row)) for row in rows]
    finally:
        book.close()


def summarize(results):
    patients = {}
    for row in results:
        if row["status"] == "scored":
            patients.setdefault(row["patient_id"], []).append(row)
    if not patients:
        raise ValueError("No lesions had sufficient coverage for scoring")
    keys = ("copy_mae_hu", "model_mae_hu")
    scores = np.asarray([[np.mean([row[key] for row in rows]) for key in keys]
                         for rows in patients.values()])
    gains = scores[:, 0] - scores[:, 1]
    statistics = dict(scored_patients=len(patients),
                      average=dict(zip(keys, scores.mean(axis=0).tolist())),
                      improved_patients=int((gains > 0).sum()),
                      mean_improvement_hu=float(gains.mean()),
                      reduction_percent=float(100 * gains.mean() / scores[:, 0].mean()))
    if len(patients) >= 20:
        indices = np.random.default_rng(42).integers(len(patients), size=(10_000, len(patients)))
        interval = np.percentile(gains[indices].mean(axis=1), [2.5, 97.5])
        statistics["mean_improvement_ci95_hu"] = interval.tolist()
    return statistics


def native_annotation(scan, label):
    directory = Path("data/raw") / scan["series_id"]
    paths = list(directory.glob("*.dcm"))
    row, column, z = (float(label[f"coord_{axis}_pre"]) for axis in "xyz")
    if len(paths) != scan["images"]:
        raise ValueError("Native DICOM series does not match manifest")
    if z != int(z) or z < 0:
        raise ValueError("Invalid annotated slice index")
    # The worksheet uses row/column order and the zero-based NLST slice number.
    # Native overlays confirm the slice number follows InstanceNumber, whose order
    # can be opposite to GDCM's physical ordering.
    headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in paths]
    matching = [header for header in headers if int(header.InstanceNumber) == int(z) + 1]
    if len(matching) != 1 or matching[0].SeriesInstanceUID != scan["series_id"]:
        raise ValueError("Annotated slice could not be uniquely matched")
    header = matching[0]
    if not (0 <= column < header.Columns and 0 <= row < header.Rows):
        raise ValueError("Lesion pixel outside the referenced slice")
    return header, row, column


def physical_point(scan, label):
    header, row, column = native_annotation(scan, label)
    direction = np.asarray(header.ImageOrientationPatient, dtype=float).reshape(2, 3)
    dy, dx = map(float, header.PixelSpacing)
    return tuple(np.asarray(header.ImagePositionPatient, dtype=float)
                 + column * dx * direction[0] + row * dy * direction[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/cohort1000-processed.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/published-nodule-verified"))
    args = parser.parse_args()
    labels = workbook("pointannotations_all_dicomslices_pnl")
    reference = {}
    for row in workbook("regpairs_all"):
        if row["study_yr_b"] != 0 or row["study_yr"] != 1:
            continue
        patient = str(row["pid"])
        if patient in reference:
            raise ValueError("The annual pair table has an ambiguous patient-to-series mapping")
        reference[patient] = (row["SeriesInstanceUID_b"], row["SeriesInstanceUID_fu"])
    manifest = json.loads(args.manifest.read_text())
    selected = []
    for case in manifest:
        if case["split"] != "test" or case["preprocessing_status"] != "ready":
            continue
        t0, t1 = case["scans"]
        pid = str(case["patient_id"])
        if reference.get(pid) != (t0["series_id"], t1["series_id"]):
            continue
        selected.extend((case, label) for label in labels if str(label["pid"]) == pid
                        and label["study_yr"] == 1 and label["pseudo_nl"] == 0)
    if not selected:
        raise ValueError("No eligible published lesion points matched the manifest")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = load_model(Path("models/cohort150.pt"), device)
    results = []
    for index, (case, label) in enumerate(selected, 1):
        path = Path(case["path"])
        with np.load(path, allow_pickle=False) as data:
            earlier, later = (data[key].clip(LOW, HIGH) for key in ("hu", "later"))
            spacing = data["spacing_xyz"]
            direction = data["direction_xyz"].reshape(3, 3)
            moving_point = physical_point(case["scans"][1], label)
            inverse = sitk.ReadTransform(str(path.with_suffix(".h5"))).GetInverse()
            fixed_point = inverse.TransformPoint(moving_point)
            xyz = np.linalg.solve(direction, np.asarray(fixed_point) - data["origin_xyz"]) / spacing
            zyx = xyz[::-1]
            grids = np.ogrid[tuple(slice(n) for n in earlier.shape)]
            sphere = sum(((g-c)*s)**2 for g,c,s in zip(grids,zyx,spacing[::-1])) <= RADIUS**2
            region = sphere & data["covered"]
            expected_voxels = 4 * np.pi * RADIUS**3 / (3 * np.prod(spacing))
            coverage = region.sum() / expected_voxels
        if coverage < 0.90 or np.any(zyx < 0) or np.any(zyx >= earlier.shape):
            results.append(dict(case=index, status="excluded", reason="insufficient region coverage"))
            continue
        prediction = forecast(model, earlier, model.patch, device)
        z = int(np.clip(round(zyx[0]), 0, earlier.shape[0]-1))
        fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
        for ax, image, title in zip(axes, (earlier, prediction, later),
                                    ("Earlier CT / copy", "Forecast", "Actual follow-up")):
            ax.imshow(image[z], cmap="gray", vmin=-1000, vmax=200, origin="lower")
            ax.contour(sphere[z], levels=[0.5], colors="cyan")
            ax.set_xlim(zyx[2]-18, zyx[2]+18)
            ax.set_ylim(zyx[1]-18, zyx[1]+18)
            ax.set_title(title)
            ax.axis("off")
        fig.savefig(args.output / f"point-{index:02}.png", dpi=140)
        plt.close(fig)
        results.append(dict(case=index, patient_id=case["patient_id"], status="scored", region_voxels=int(region.sum()),
                            copy_mae_hu=float(np.abs(earlier[region]-later[region]).mean()),
                            model_mae_hu=float(np.abs(prediction[region]-later[region]).mean())))
    statistics = summarize(results)
    output = dict(radius_mm=RADIUS, checkpoint="cohort150.pt",
                  coordinates="native DICOM row/column and InstanceNumber=z+1",
                  points=results, **statistics)
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(statistics, indent=2))


if __name__ == "__main__":
    main()
