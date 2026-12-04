"""Estimate annual box-span change around baseline NLSTx nodule locations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from src.evaluate_nodule_detector import RADIUS_MM, image_on_grid, load_detector, match
from src.model import forecast, load_model


def confirmed_match(result, reference):
    return result is not None and bool(
        np.linalg.norm(np.asarray(result["center_lps"])-reference) <= RADIUS_MM
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("native_audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = {r["patient_id"]: r for r in json.loads(args.manifest.read_text(encoding="utf-8"))}
    links = json.loads(args.native_audit.read_text(encoding="utf-8"))["links"]
    device = torch.device("cuda")
    model = load_model(Path("models/cohort150.pt"), device)
    detector = load_detector(device)
    records = []
    for label in links:
        row = {"case": label["case"], "status": "excluded"}
        records.append(row)
        case = manifest[label["patient_id"]]
        if label["status"] != "verified" or case["preprocessing_status"] != "ready":
            row["reason"] = "native annotation or pair quality check"
            continue
        t0 = np.asarray(label["t0_center_lps"])
        path = Path(case["path"])
        t1 = np.asarray(sitk.ReadTransform(str(path.with_suffix(".h5"))).GetInverse().TransformPoint(
            tuple(label["t1_center_lps"])))
        if np.linalg.norm(t0-t1) > RADIUS_MM:
            row["reason"] = "same-nodule centers outside the registered match radius"
            continue
        with np.load(path, allow_pickle=False) as data:
            earlier = data["hu"]
            images = {name: image_on_grid(hu, data) for name,hu in
                      (("earlier", earlier), ("forecast", forecast(model, earlier, model.patch, device)),
                       ("actual", data["later"]))}
            coverage = image_on_grid(data["covered"], data)
            location = coverage.TransformPhysicalPointToIndex(tuple(t1))
            if any(q < 0 or q >= n for q,n in zip(location, coverage.GetSize())) or not coverage.GetPixel(location):
                row["reason"] = "annotated target center outside coverage"
                continue
        candidates = {name: match(detector, image, t0, device) for name,image in images.items()}
        matched = {name: confirmed_match(result, t0 if name == "earlier" else t1)
                   for name,result in candidates.items()}
        row.update(status="detector_checked", matched=matched, candidates=candidates,
                   observed_change_mm=label["delta_mm"])
        if matched["earlier"] and matched["forecast"]:
            delta = candidates["forecast"]["axial_box_span_mm"]-candidates["earlier"]["axial_box_span_mm"]
            row.update(forecast_delta_mm=delta,
                       forecast_error_mm=abs(delta-label["delta_mm"]),
                       zero_change_error_mm=abs(label["delta_mm"]))
        if matched["earlier"] and matched["actual"]:
            delta = candidates["actual"]["axial_box_span_mm"]-candidates["earlier"]["axial_box_span_mm"]
            row["actual_detector_change_error_mm"] = abs(delta-label["delta_mm"])
        print(f"Checked candidate boxes for pair {label['case']}/{len(links)}", flush=True)
    measured = [r for r in records if "forecast_error_mm" in r]
    control = [r["actual_detector_change_error_mm"] for r in records if "actual_detector_change_error_mm" in r]
    checked = [r for r in records if r["status"] == "detector_checked"]
    stats = dict(checked_links=len(checked), exclusions=Counter(r["reason"] for r in records
                                                               if r["status"] == "excluded"),
                 matched={k: sum(row["matched"][k] for row in checked) for k in ("earlier","forecast","actual")},
                 measured_forecast_links=len(measured), measured_actual_control_links=len(control))
    if measured:
        stats.update({key: float(np.mean([r[key] for r in measured]))
                      for key in ("forecast_error_mm", "zero_change_error_mm")})
    if control:
        stats["actual_detector_change_error_mm"] = float(np.mean(control))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats | {"records": records}, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
