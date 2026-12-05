"""Match one noncontrast AirRC label to its exact clinical source CT."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import struct
from time import monotonic
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import requests
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import SimpleITK as sitk
import torch

from src.audit_short_ct_catalog import ENDPOINT
from src.measure_internal_anatomy import physical, segment
from src.preprocess import load_series
from src.target_cycle import read, save

RAW = Path("data/raw/airrc")
OUT = Path("reports/next-validation/airrc")
LIMIT = 160_000_000


def labels_zip():
    offsets, archive = [], bytearray()
    for name in [*(f"labelsTr.z{i:02}" for i in range(1, 8)), "labelsTr.zip"]:
        offsets.append(len(archive))
        archive.extend((RAW / name).read_bytes())
    end = archive.rfind(b"PK\x05\x06")
    _, disk, central_disk, _, entries, size, start, comment = struct.unpack_from("<4s4H2LH", archive, end)
    if disk != 7 or central_disk != 7 or start + offsets[disk] + size != end or comment:
        raise ValueError("Unexpected AirRC split ZIP format")
    position = start + offsets[disk]
    struct.pack_into("<4H2L", archive, end + 4, 0, 0, entries, entries, size, position)
    for _ in range(entries):
        if archive[position:position+4] != b"PK\x01\x02":
            raise ValueError("Invalid ZIP central entry")
        name, extra, note, part = struct.unpack_from("<4H", archive, position+28)
        old = struct.unpack_from("<L", archive, position+42)[0]
        struct.pack_into("<H", archive, position+34, 0)
        struct.pack_into("<L", archive, position+42, old + offsets[part])
        position += 46 + name + extra + note
    return ZipFile(BytesIO(archive))


def select():
    metadata = openpyxl.load_workbook(RAW / "metadata.xlsx", read_only=True).active
    candidates = {str(row[1]): str(row[3]) for row in list(metadata.values)[1:] if row[-1] == "Non-Contrast"}
    reply = requests.get(ENDPOINT, params={"Collection": "LIDC-IDRI", "Modality": "CT"}, timeout=45)
    reply.raise_for_status()
    reserved = set()
    for folder in Path("data/manifests").glob("*.json"):
        rows = read(folder)
        if isinstance(rows, list):
            reserved.update(str(s["series_id"]) for r in rows if isinstance(r, dict) for s in r.get("scans", []) if "series_id" in s)
    with labels_zip() as archive:
        candidates = {uid: patient for uid, patient in candidates.items() if f"labelsTr/{uid}.nii.gz" in archive.namelist()}
    selected = [row for row in reply.json() if row["SeriesInstanceUID"] in candidates
                and row["SeriesInstanceUID"] not in reserved
                and 0 < int(row.get("FileSize") or 0) <= LIMIT]
    if not selected:
        raise ValueError("No exact noncontrast series with labels in the public CT catalog")
    row = min(selected, key=lambda item: (int(item["FileSize"]), item["SeriesInstanceUID"]))
    uid = row["SeriesInstanceUID"]
    plan = dict(series_uid=uid, source_patient=row["PatientID"], metadata_patient=candidates[uid],
                url=ENDPOINT.replace("getSeries", "getImage"), expected_instances=int(row["ImageCount"]),
                catalog_bytes=int(row["FileSize"]), max_transfer_bytes=LIMIT, exact_matches=len(selected))
    save(OUT / "plan.local.json", plan)
    print(f"Verified {len(selected)} exact matches within the download cap. Selected {plan['catalog_bytes']} bytes.", flush=True)


def score(native_first=False):
    plan = read(OUT / "plan.local.json")
    uid = plan["series_uid"]
    folder = RAW / "pilot-ct"
    folder.mkdir(exist_ok=True)
    if len(list(folder.glob("*.dcm"))) != plan["expected_instances"]:
        with requests.get(plan["url"], params={"SeriesInstanceUID": uid}, stream=True, timeout=(15, 60)) as reply:
            reply.raise_for_status()
            payload = BytesIO()
            for block in reply.iter_content(1024**2):
                if payload.tell() + len(block) > LIMIT:
                    raise ValueError("Pilot exceeded transfer cap")
                payload.write(block)
        with ZipFile(payload) as ct_zip:
            members = [member for member in ct_zip.infolist() if member.filename.endswith(".dcm")]
            if len(members) != plan["expected_instances"] or sum(m.file_size for m in members) > LIMIT * 3:
                raise ValueError("Unexpected DICOM archive size or instance count")
            for index, member in enumerate(members):
                (folder / f"{index:04}.dcm").write_bytes(ct_zip.read(member))
    ct = load_series(folder, uid, plan["source_patient"])
    with labels_zip() as archive:
        payload = archive.read(f"labelsTr/{uid}.nii.gz")
    mask_path = RAW / "pilot-reference.nii.gz"
    mask_path.write_bytes(payload)
    label = sitk.ReadImage(str(mask_path))
    if not np.allclose(label.GetSpacing(), 1, atol=1e-4):
        raise ValueError("Unexpected reference spacing")
    names = {"airways": (1,), "vessels": (3, 4)}
    labels = sitk.GetArrayFromImage(label)
    grid = sitk.Resample(ct, label, sitk.Transform(), sitk.sitkLinear, -2048, sitk.sitkFloat32)
    coverage = sitk.GetArrayViewFromImage(grid) != -2048
    if np.any(labels > 4) or np.mean(coverage[labels > 0]) < 0.99:
        raise ValueError("Reference label values or overlap are invalid")
    started = monotonic()
    result_path = OUT / ("native-result.json" if native_first else "result.json")
    previous = read(result_path) if result_path.exists() else {}
    torch.cuda.reset_peak_memory_stats()
    if native_first:
        native_masks = segment(ct, OUT / "total-segmentator-native")
        predicted = {}
        for name, mask in native_masks.items():
            image = sitk.GetImageFromArray(mask.astype(np.uint8))
            image.CopyInformation(ct)
            aligned = sitk.Resample(image, label, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            predicted[name] = sitk.GetArrayFromImage(aligned) > 0
    else:
        predicted = segment(grid, OUT / "total-segmentator")
    result = {}
    center = grid.TransformContinuousIndexToPhysicalPoint(tuple((np.array(grid.GetSize())-1)/2))[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (name, codes) in zip(axes, names.items()):
        ref = np.isin(labels, codes) & coverage
        estimate = predicted[name] & coverage
        if not ref.any() or not estimate.any():
            raise ValueError(f"Empty mask for {name}")
        a, b = (physical(grid, np.argwhere(skeletonize(mask))) for mask in (ref, estimate))
        recall = cKDTree(b).query(a)[0] <= 2
        precision = cKDTree(a).query(b)[0] <= 2
        lateral_a = np.abs(a[:, 0]-center) >= 35.
        lateral_b = np.abs(b[:, 0]-center) >= 35.
        result[name] = dict(recall=float(recall.mean()),
                            precision=float(precision.mean()),
                            lateral_recall=float(recall[lateral_a].mean()) if lateral_a.any() else None,
                            lateral_precision=float(precision[lateral_b].mean()) if lateral_b.any() else None,
                            reference_lateral_points=int(lateral_a.sum()),
                            predicted_lateral_points=int(lateral_b.sum()),
                            dice=float(2*(ref & estimate).sum() / (ref.sum() + estimate.sum())))
        z = int(np.argmax(ref.sum(axis=(1, 2))))
        ax.imshow(sitk.GetArrayViewFromImage(grid)[z], cmap="gray", vmin=-1000, vmax=200)
        ax.contour(ref[z], levels=[.5], colors="cyan", linewidths=.75)
        if estimate[z].any():
            ax.contour(estimate[z], levels=[.5], colors="orange", linewidths=.75)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle("AirRC reference (cyan) and TotalSegmentator (orange)")
    fig.savefig(OUT / ("native-overlay.png" if native_first else "overlay.png"), dpi=140)
    plt.close(fig)
    summary = dict(cases=1, reference_sha256=sha256(mask_path.read_bytes()).hexdigest(),
                   source_spacing=ct.GetSpacing(), reference_spacing=label.GetSpacing(), results=result,
                   segmentation_grid="native" if native_first else "reference 1 mm",
                   seconds=previous.get("seconds", monotonic()-started),
                   peak_vram_mib=previous.get("peak_vram_mib", torch.cuda.max_memory_allocated()/2**20))
    save(result_path, summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--native", action="store_true", help="Segment at native spacing before label-grid comparison")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    score(args.native) if args.score else select()
