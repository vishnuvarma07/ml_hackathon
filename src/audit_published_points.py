"""Check native DICOM pixels and visuals for published TCIA lesion points."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pydicom

from src.evaluate_published_nodules import native_annotation, workbook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = {str(r["patient_id"]): r for r in json.loads(args.manifest.read_text(encoding="utf-8"))}
    reference = {str(r["pid"]): (r["SeriesInstanceUID_b"], r["SeriesInstanceUID_fu"])
                 for r in workbook("regpairs_all") if r["study_yr_b"] == 0 and r["study_yr"] == 1}
    if any(tuple(t["series_id"] for t in case["scans"]) != reference.get(pid)
           for pid,case in cases.items()):
        raise ValueError("The manifest does not match the exact published CT pair table")
    labels = [r for r in workbook("pointannotations_all_dicomslices_pnl")
              if str(r["pid"]) in cases and r["study_yr"] == 1 and r["pseudo_nl"] == 0]
    if {str(r["pid"]) for r in labels} != set(cases):
        raise ValueError("Some patients have no confirmed new-lesion annotation")
    panels, failures, encodings = [], Counter(), Counter()
    for i, label in enumerate(labels, 1):
        scan = cases[str(label["pid"])]["scans"][1]
        try:
            header, y, x = native_annotation(scan, label)
            data = pydicom.dcmread(header.filename)
            hu = data.pixel_array.astype(np.float32) * float(data.RescaleSlope) + float(data.RescaleIntercept)
        except (OSError, ValueError, RuntimeError) as error:
            failures[type(error).__name__] += 1
            print(f"Could not verify point {i} ({type(error).__name__})", flush=True)
            continue
        encodings[str(data.file_meta.TransferSyntaxUID)] += 1
        image = Image.fromarray(np.uint8(np.clip((hu+1000)/1200, 0, 1)*255)).convert("RGB")
        ImageDraw.Draw(image).ellipse((x-4, y-4, x+4, y+4), outline="cyan", width=1)
        panels.append((i, image.crop((round(x-45), round(y-45), round(x+45), round(y+45))).resize((170, 170))))
    args.output.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(panels), 20):
        group = panels[offset:offset+20]
        sheet = Image.new("RGB", (870, 190*((len(group)+4)//5)), "white")
        draw = ImageDraw.Draw(sheet)
        for j, (i, image) in enumerate(group):
            x, y = (j%5)*174, (j//5)*190
            draw.text((x+5,y+2), f"Point {i}", fill="black")
            sheet.paste(image, (x,y+18))
        sheet.save(args.output / f"native-{offset//20+1}.png")
    summary = dict(expected_points=len(labels), native_point_checks_passed=len(panels),
                   point_failures=failures, expected_patients=len(cases), transfer_syntaxes=encodings)
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if len(panels) != len(labels):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
