"""Synthetic DICOM/HU, registration, split, train, eval and inference smoke."""
import argparse
import json
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
import SimpleITK as sitk
import torch

from src.data import save, validate
from src.evaluate import evaluate
from src.model import infer
from src.preprocess import align, load_series, lung_mask, prepare_earlier, volume_fields, write_qc
from src.train import train


def write_series(folder, hu):
    folder.mkdir(parents=True, exist_ok=True)
    uid = "1.2.826.0.1.3680043.10.999.1"
    for z, plane in enumerate(hu):
        sop = f"{uid}.{z + 1}"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = sop
        path = folder / f"{z:03}.dcm"
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, sop
        ds.SeriesInstanceUID, ds.StudyInstanceUID = uid, "1.2.826.0.1.3680043.10.999"
        ds.PatientID, ds.Modality = "synthetic", "CT"
        ds.Rows, ds.Columns = plane.shape
        ds.PixelSpacing = [2, 2]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, z * 2]
        ds.InstanceNumber = z + 1
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleSlope, ds.RescaleIntercept, ds.RescaleType = 2, -1024, "HU"
        ds.PixelData = ((plane + 1024) // 2).astype("<u2").tobytes()
        ds.save_as(path, enforce_file_format=True)


def smoke(output, device, realistic):
    output.mkdir(parents=True, exist_ok=True)
    z, y, x = np.indices((48, 40, 40))
    chest = ((z - 23) / 25)**2 + ((y - 19) / 17)**2 + ((x - 19) / 18)**2 < 1
    lungs = np.zeros_like(chest)
    for center in (13, 25):
        lungs |= ((z - 23) / 18)**2 + ((y - 19) / 10)**2 + ((x - center) / 5)**2 < 1
    earlier = np.where(lungs, -802, np.where(chest, 40, -1000))
    write_series(output / "dicom", earlier)
    fixed = prepare_earlier(load_series(output / "dicom"))
    fields = volume_fields(fixed)
    np.testing.assert_array_equal(fields["hu"], earlier)
    mask = lung_mask(fields["hu"])
    later = fields["hu"].copy()
    later[lungs & ((x - 13)**2 + (y - 19)**2 + (z - 23)**2 < 9)] = -500
    moving = sitk.GetImageFromArray(later)
    moving.CopyInformation(fixed)
    target, covered, _ = align(fixed, moving, mask)
    assert covered[mask].mean() > 0.98
    write_qc(output / "registration.png", fields["hu"], target, mask)
    rows = []
    for number, split in enumerate(("train", "val", "test"), 1):
        path = output / f"{split}.npz"
        distinct = fields["hu"].copy()
        distinct[lungs] += number * 2
        np.savez_compressed(path, **{**fields, "hu": distinct}, later=target + number * 2,
                            lung=mask, covered=covered)
        rows.append(dict(patient_id=f"synthetic-{number}", split=split, path=str(path),
                         preprocessing_status="ready", pairing_status="synthetic",
                         scans=[dict(time_point=t, series_id=f"1.2.3.{number}.{i}")
                                for i, t in enumerate(("T0", "T1"))]))
    validate(rows)
    manifest = output / "manifest.json"
    save(manifest, rows)
    config = json.loads(Path("configs/smoke.json").read_text(encoding="utf-8"))
    if realistic:
        pilot = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
        config.update(patch=pilot["patch"], width=pilot["width"])
    if device.type == "cuda":
        value = (torch.arange(4, device=device) ** 2).sum().item()
        assert value == 14
        print(f"CUDA tensor result: {value}, GPU: {torch.cuda.get_device_name(device)}")
    checkpoint = output / "smoke.pt"
    train(config, manifest, checkpoint, device)
    evaluate(manifest, checkpoint, output, config["patch"], device)
    source = output / "input.npz"
    destination = output / "mock.npz"
    np.savez_compressed(source, **fields)
    infer(source, destination, None, True, device)
    infer(source, output / "forecast.npz", checkpoint, False, device)
    with np.load(destination, allow_pickle=False) as result:
        np.testing.assert_array_equal(result["hu"], earlier)
    print("Synthetic smoke passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=Path("reports/smoke"))
    parser.add_argument("--pilot-shape", action="store_true")
    args = parser.parse_args()
    smoke(args.output, torch.device(args.device), args.pilot_shape)
