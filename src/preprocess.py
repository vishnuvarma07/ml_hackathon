"""Convert legacy chest CT to HU on an earlier-scan LPS grid."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
from threading import Lock
import time

import numpy as np
import pydicom
from scipy import ndimage
import SimpleITK as sitk

from .data import PLAN, ROOT, save, validate

PROCESSED = ROOT / "manifests/processed.json"
LOW, HIGH = -1000, 400
SPACING = (2.0, 2.0, 2.0)
PLOT_LOCK = Lock()


def load_series(directory, uid=None, patient=None, minimum=40, expected=None):
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(str(directory))
    if uid is None:
        if len(ids or ()) != 1:
            raise ValueError("Expected exactly one DICOM series")
        uid = ids[0]
    files = reader.GetGDCMSeriesFileNames(str(directory), uid)
    if len(files) < minimum:
        raise ValueError("Too few slices")
    if expected and len(files) != expected["images"]:
        raise ValueError("DICOM slice count does not match the catalog")
    headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in files]
    first = headers[0]
    if any(h.Modality != "CT" or "LOCALIZER" in h.get("ImageType", [])
           or h.get("RescaleType", "HU") != "HU" or "RescaleSlope" not in h
           or "RescaleIntercept" not in h or h.SeriesInstanceUID != uid
           or h.PatientID != first.PatientID or (patient is not None and h.PatientID != patient)
           or h.StudyInstanceUID != first.StudyInstanceUID
           or (expected is not None and h.StudyInstanceUID != expected["study_id"])
           or (expected is not None and h.StudyDate != expected["date"][:10].replace("-", ""))
           or (h.Rows, h.Columns) != (first.Rows, first.Columns)
           or not np.allclose(h.PixelSpacing, first.PixelSpacing, atol=1e-4)
           or not np.allclose(h.ImageOrientationPatient, first.ImageOrientationPatient, atol=1e-4)
           for h in headers):
        raise ValueError("Inconsistent CT headers or missing HU conversion")
    positions = np.array([h.ImagePositionPatient for h in headers])
    axes = np.array(first.ImageOrientationPatient).reshape(2, 3)
    normal = np.cross(*axes)
    steps = np.diff(positions, axis=0)
    spacing = steps @ normal
    if (np.any(spacing <= 0) or not np.allclose(spacing, np.median(spacing), atol=0.15)
            or np.max(np.linalg.norm(steps - spacing[:, None] * normal, axis=1)) > 0.15
            or len({h.SOPInstanceUID for h in headers}) != len(headers)):
        raise ValueError("Duplicate, irregular or tilted slices")
    # GDCM applies the DICOM rescale slope and intercept when decoding.
    reader.SetFileNames(files)
    reader.SetOutputPixelType(sitk.sitkFloat32)
    image = sitk.DICOMOrient(reader.Execute(), "LPS")
    volume = sitk.GetArrayViewFromImage(image)
    if not np.isfinite(volume).all() or np.percentile(volume, 99) < -300:
        raise ValueError("Invalid CT intensity distribution")
    return image


def prepare_earlier(image):
    size = tuple(int(np.ceil((n - 1) * old / new)) + 1
                 for n, old, new in zip(image.GetSize(), image.GetSpacing(), SPACING))
    if np.prod(size) > 30_000_000:
        raise ValueError("Resampled volume exceeds pilot limit")
    return sitk.Resample(image, size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(),
                         SPACING, image.GetDirection(), LOW, sitk.sitkFloat32)


def lung_mask(hu):
    # Keep interior air components and fill small holes without filling the mediastinum.
    candidate = hu < -400
    labels, _ = ndimage.label(candidate)
    external = np.unique(np.concatenate([labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                                         labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]))
    counts = np.bincount(labels.ravel())
    counts[external] = 0
    counts[0] = 0
    largest = np.argsort(counts)[-2:]
    mask = np.isin(labels, largest[counts[largest] >= max(20, hu.size * 0.003)])
    if mask.sum() < hu.size * 0.01:
        # A single connection to the exterior can merge an entire lung with
        # background in 3D. First remove boundary-connected air per axial slice.
        enclosed = np.zeros_like(candidate)
        for index, plane in enumerate(candidate):
            air, _ = ndimage.label(plane)
            border = np.unique(np.concatenate((air[0], air[-1], air[:, 0], air[:, -1])))
            enclosed[index] = plane & ~np.isin(air, border)
        structures, _ = ndimage.label(enclosed)
        sizes = np.bincount(structures.ravel())
        sizes[0] = 0
        largest = np.argsort(sizes)[-2:]
        mask = np.isin(structures, largest[sizes[largest] >= max(20, hu.size * 0.003)])
    for index, plane in enumerate(mask):
        closed = ndimage.binary_closing(plane, iterations=1)
        holes, _ = ndimage.label(ndimage.binary_fill_holes(closed) & ~closed)
        sizes = np.bincount(holes.ravel())
        mask[index] = closed | ((holes != 0) & (sizes[holes] <= 64))
    if mask.sum() < hu.size * 0.01:
        raise ValueError("Insufficient input lung mask")
    return mask


def align(fixed, moving, mask):
    initial = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                               sitk.CenteredTransformInitializerFilter.GEOMETRY)
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(32)
    registration.SetMetricSamplingStrategy(registration.REGULAR)
    registration.SetMetricSamplingPercentage(0.25, 42)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsRegularStepGradientDescent(1.0, 0.01, 80)
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel([2, 1])
    registration.SetSmoothingSigmasPerLevel([1, 0])
    registration.SetInitialTransform(initial, inPlace=False)
    transform = registration.Execute(fixed, moving)
    if not np.isfinite(registration.GetMetricValue()):
        raise ValueError("Invalid registration metric")
    support = sitk.Image(moving.GetSize(), sitk.sitkUInt8) + 1
    support.CopyInformation(moving)
    covered = sitk.GetArrayFromImage(sitk.Resample(support, fixed, transform, sitk.sitkNearestNeighbor)) != 0
    if covered[mask].mean() < 0.90:
        raise ValueError("Follow-up covers less than 90% of the input lung mask")
    target = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, LOW, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(target), covered, transform


def volume_fields(image):
    return dict(hu=sitk.GetArrayFromImage(image), spacing_xyz=image.GetSpacing(),
                origin_xyz=image.GetOrigin(), direction_xyz=np.asarray(image.GetDirection()).reshape(3, 3))


def write_qc(path, earlier, later, mask):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
    center = np.argwhere(mask).mean(axis=0).astype(int)
    for axis, label in enumerate(("Axial", "Coronal", "Sagittal")):
        for row, (name, volume) in enumerate((("Earlier", earlier), ("Aligned later", later))):
            ax = axes[row, axis]
            ax.imshow(np.take(volume, center[axis], axis=axis), cmap="gray",
                      vmin=-1000, vmax=200, origin="lower")
            ax.contour(np.take(mask, center[axis], axis=axis), levels=[0.5],
                       colors="cyan", linewidths=0.5)
            ax.set_title(f"{name} · {label}")
            ax.axis("off")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def process_pair(pair, destination):
    try:
        scans = [load_series(ROOT / "raw" / entry["series_id"], entry["series_id"],
                             pair["patient_id"], expected=entry) for entry in pair["scans"]]
        fixed = prepare_earlier(scans[0])
        fields = volume_fields(fixed)
        mask = lung_mask(fields["hu"])
        later, covered, transform = align(fixed, scans[1], mask)
        path = destination / (pair["scans"][0]["series_id"] + ".npz")
        sitk.WriteTransform(transform, str(path.with_suffix(".h5")))
        with PLOT_LOCK:
            write_qc(path.with_suffix(".png"), fields["hu"], later, mask)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **fields, later=later, lung=mask, covered=covered)
        temp.replace(path)
        pair.update(path=path.as_posix(), preprocessing_status="ready",
                    lung_coverage=float(covered[mask].mean()),
                    qc_image=path.with_suffix(".png").as_posix())
    except (RuntimeError, ValueError, OSError, AttributeError) as error:
        pair.update(preprocessing_status="failed", error=str(error))
    return pair


def process(manifest=PLAN, output=PROCESSED, reuse=None, workers=1, await_raw_seconds=0):
    pairs = json.loads(manifest.read_text(encoding="utf-8"))
    validate(pairs)
    destination = ROOT / "processed"
    if output.resolve() != PROCESSED.resolve():
        destination /= output.stem
    destination.mkdir(parents=True, exist_ok=True)
    previous = {}
    if reuse:
        rows = json.loads(reuse.read_text(encoding="utf-8"))
        validate(rows)
        previous = {r["patient_id"]: r for r in rows}
    pending = []
    for index, pair in enumerate(pairs):
        prior = previous.get(pair["patient_id"])
        if (prior and prior["scans"] == pair["scans"] and prior["split"] == pair["split"]
                and (prior["preprocessing_status"] == "failed"
                     or (prior["preprocessing_status"] == "ready" and
                         Path(prior["path"]).is_file() and Path(prior["qc_image"]).is_file()))):
            pairs[index] = prior
        else:
            pending.append((index, pair))
    if workers > 1:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    count = len(pairs) - len(pending)
    deadline = time.monotonic() + await_raw_seconds
    print(f"Reused {count}/{len(pairs)} unchanged QC records", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {}
        while pending or tasks:
            expired = time.monotonic() >= deadline
            waiting = []
            for index, pair in pending:
                ready = all((ROOT / "raw" / scan["series_id"]).is_dir() for scan in pair["scans"])
                if (ready or expired) and len(tasks) < workers:
                    tasks[pool.submit(process_pair, pair, destination)] = index
                else:
                    waiting.append((index, pair))
            pending = waiting
            if not tasks:
                time.sleep(2)
                continue
            done, _ = wait(tasks, timeout=2, return_when=FIRST_COMPLETED)
            for task in done:
                pair = task.result()
                pairs[tasks.pop(task)] = pair
                count += 1
                print(f"QC {count}/{len(pairs)}: {pair['split']} {pair['preprocessing_status']}", flush=True)
            if done:
                save(output, pairs)
    save(output, pairs)
    print(f"{sum(p['preprocessing_status'] == 'ready' for p in pairs)}/{len(pairs)} pairs ready")
    if any(p["preprocessing_status"] != "ready" for p in pairs):
        raise SystemExit(1)


def input_only(dicom, output):
    image = prepare_earlier(load_series(dicom))
    np.savez_compressed(output, **volume_fields(image))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, default=PLAN)
    parser.add_argument("--qc-manifest", type=Path, default=PROCESSED)
    parser.add_argument("--reuse-qc", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--await-raw-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.dicom and args.output:
        input_only(args.dicom, args.output)
    elif args.dicom or args.output:
        parser.error("--dicom and --output must be used together")
    else:
        process(args.manifest, args.qc_manifest, args.reuse_qc, args.workers, args.await_raw_seconds)
