"""Fetch and verify exact AirRC reference cases without training a model."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import requests
import SimpleITK as sitk

from src.plan_anatomy_expansion import OUT
from src.preprocess import load_series
from src.target_cycle import read, save
from src.validate_airrc import RAW, labels_zip


def download_case(row, folder, labels):
    uid = row["series_uid"]
    dicoms = folder / "ct"
    dicoms.mkdir(parents=True, exist_ok=True)
    if len(list(dicoms.glob("*.dcm"))) != row["expected_instances"]:
        with requests.get(row["url"], params={"SeriesInstanceUID": uid}, stream=True, timeout=(15, 60)) as reply:
            reply.raise_for_status()
            payload = BytesIO()
            for part in reply.iter_content(1024**2):
                if payload.tell() + len(part) > row["max_transfer_bytes"]:
                    raise ValueError("Downloaded series exceeds its transfer cap")
                payload.write(part)
        with ZipFile(payload) as archive:
            members = [m for m in archive.infolist() if m.filename.endswith(".dcm")]
            if (len(members) != row["expected_instances"]
                    or sum(m.file_size for m in members) > 3 * row["max_transfer_bytes"]):
                raise ValueError("DICOM archive did not match the expected series size")
            for i, member in enumerate(members):
                (dicoms / f"{i:04}.dcm").write_bytes(archive.read(member))
    image = load_series(dicoms, uid, row["source_patient"])
    path = folder / "reference.nii.gz"
    path.write_bytes(labels.read(f"labelsTr/{uid}.nii.gz"))
    label = sitk.ReadImage(str(path))
    values = sitk.GetArrayFromImage(label)
    if not np.allclose(label.GetSpacing(), 1, atol=1e-4) or not set(np.unique(values)) == {0, 1, 2, 3, 4}:
        raise ValueError("Reference grid or label classes differ from the publication")
    support = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(image)
    covered = sitk.GetArrayFromImage(sitk.Resample(
        support, label, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
    fraction = float(covered[values > 0].mean())
    if fraction < 0.99:
        raise ValueError(f"Reference foreground coverage below 99%: {fraction:.1%}")
    return dict(spacing=image.GetSpacing(), labeled_coverage=fraction, instances=row["expected_instances"])


def main():
    plan = read(OUT / "airrc-plan.local.json")
    result_path = OUT / "airrc-results.local.json"
    rows = read(result_path) if result_path.exists() else []
    with labels_zip() as labels:
        for i, candidate in enumerate(plan, 1):
            if any(r["case"] == i and r["status"] == "ready" for r in rows):
                continue
            try:
                result = download_case(candidate, RAW / "expansion" / f"case-{i:02}", labels)
                result["status"] = "ready"
            except (OSError, RuntimeError, ValueError, requests.RequestException) as error:
                result = dict(status="failed", reason=str(error))
            rows = [r for r in rows if r["case"] != i] + [dict(case=i, **result)]
            save(result_path, rows)
            print(f"AirRC case {i}: {result['status']}", flush=True)


if __name__ == "__main__":
    main()
