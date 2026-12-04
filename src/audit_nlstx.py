"""Verify published NLSTx visit links and measure native reference box spans."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pydicom
import requests
import SimpleITK as sitk


CSV_URL = "https://raw.githubusercontent.com/benVZ/NLSTx/main/nlstx_dataset.csv"
CSV_SHA256 = "bfc7034d6667ab895b88580fc98e5074c31ae1c376c138b480d69897eb7423e8"
BOX_COLUMNS = [f"Bounding box {key} (pixels)" for key in ("x", "y", "width", "height")]


def links(manifest):
    response = requests.get(CSV_URL, timeout=30)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != CSV_SHA256:
        raise ValueError("NLSTx source changed. Verify the new annotations before use.")
    cases = {str(row["patient_id"]): row for row in manifest}
    selected = defaultdict(list)
    for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))):
        case = cases.get(row["PID"])
        if case is None or row["study_yr"] not in {"0", "1"} or not row["Abnormality UID"]:
            continue
        if row["seriesinstanceuids"] == case["scans"][int(row["study_yr"])]["series_id"]:
            selected[row["PID"], row["Abnormality UID"]].append(row)
    return [(cases[pid], sorted(rows, key=lambda r: r["study_yr"]))
            for (pid, _), rows in selected.items()
            if sorted(r["study_yr"] for r in rows) == ["0", "1"]]


def native_box(scan, annotation):
    uid = scan["series_id"]
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(Path("data/raw") / uid), uid)
    instance = float(annotation["Slice number"])
    if len(files) != scan["images"] or instance != int(instance):
        raise ValueError("DICOM count or annotation slice number failed verification")
    # Native overlays distinguish InstanceNumber from physical-order slice indices.
    paths = [f for f in files if int(pydicom.dcmread(f, stop_before_pixels=True).InstanceNumber)
             == int(instance)]
    if len(paths) != 1:
        raise ValueError("Annotated DICOM InstanceNumber is ambiguous or missing")
    ds = pydicom.dcmread(paths[0])
    x, y, w, h = (float(annotation[column]) for column in BOX_COLUMNS)
    if ds.SeriesInstanceUID != uid or not (0 <= x < x+w <= ds.Columns and 0 <= y < y+h <= ds.Rows):
        raise ValueError("Annotation is outside the referenced series")
    dy, dx = map(float, ds.PixelSpacing)
    cos_x, cos_y = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
    lps = np.asarray(ds.ImagePositionPatient, dtype=float) + (x+w/2)*dx*cos_x + (y+h/2)*dy*cos_y
    pixels = ds.pixel_array.astype(np.float32)*float(ds.RescaleSlope) + float(ds.RescaleIntercept)
    image = Image.fromarray(np.uint8(np.clip((pixels+1000)/1200, 0, 1)*255)).convert("RGB")
    ImageDraw.Draw(image).rectangle((x, y, x+w, y+h), outline="cyan", width=2)
    cx, cy = x+w/2, y+h/2
    image = image.crop((round(cx-45), round(cy-45), round(cx+45), round(cy+45))).resize((180, 180))
    return lps, max(w*dx, h*dy), image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if any(r["split"] != "test" for r in manifest):
        raise ValueError("Expected only held-out cases")
    published = links(manifest)
    linked_patients = {row["patient_id"] for row, _ in published}
    if linked_patients != {row["patient_id"] for row in manifest}:
        raise ValueError("The frozen pilot did not match every patient to a published link")
    args.output.mkdir(parents=True, exist_ok=True)
    measured, panels = [], []
    for i, (case, annotations) in enumerate(published, 1):
        row = {"case": i, "patient_id": case["patient_id"], "status": "verified"}
        try:
            earlier, later = [native_box(scan, ann) for scan, ann in zip(case["scans"], annotations)]
        except (RuntimeError, ValueError, AttributeError, OSError) as error:
            measured.append(row | {"status": "excluded", "reason": str(error)})
            continue
        row.update(t0_center_lps=earlier[0].tolist(), t1_center_lps=later[0].tolist(),
                   t0_box_span_mm=earlier[1], t1_box_span_mm=later[1],
                   delta_mm=later[1]-earlier[1], registration_status=case["preprocessing_status"])
        if case["preprocessing_status"] == "ready":
            inverse = sitk.ReadTransform(str(Path(case["path"]).with_suffix(".h5"))).GetInverse()
            mapped = inverse.TransformPoint(tuple(later[0]))
            row["aligned_center_offset_mm"] = float(np.linalg.norm(np.asarray(mapped)-earlier[0]))
        measured.append(row)
        panels.append((row, earlier[2], later[2]))
    for offset in range(0, len(panels), 12):
        page = panels[offset:offset+12]
        sheet = Image.new("RGB", (370*3, 205*((len(page)+2)//3)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, (row, earlier, later) in enumerate(page):
            x, y = 370*(k%3), 205*(k//3)
            draw.text((x+5, y+3), f"Pair {row['case']}: T0 {row['t0_box_span_mm']:.1f} mm    T1 {row['t1_box_span_mm']:.1f} mm", fill="black")
            sheet.paste(earlier, (x, y+20))
            sheet.paste(later, (x+182, y+20))
        sheet.save(args.output / f"native-boxes-{offset//12+1}.png")
    changes = [x["delta_mm"] for x in measured if x["status"] == "verified"]
    if not changes:
        raise ValueError("No native reference boxes could be measured")
    offsets = [r["aligned_center_offset_mm"] for r in measured if "aligned_center_offset_mm" in r]
    stats = dict(planned_patients=len(manifest), exact_links=len(published),
                 verification=Counter(r["status"] for r in measured),
                 zero_change_box_span_mae_mm=float(np.mean(np.abs(changes))),
                 observed_change_range_mm=[min(changes), max(changes)],
                 qc_ready_links=len(offsets),
                 median_aligned_center_offset_mm=float(np.median(offsets)) if offsets else None)
    (args.output/"metrics.json").write_text(json.dumps(stats | {"links": measured}, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
