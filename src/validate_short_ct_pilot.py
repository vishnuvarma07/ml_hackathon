"""Check DICOM timing and copy-forward registration for one CMB-LCA pair."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pydicom
import requests
import SimpleITK as sitk
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from src.audit_short_ct_catalog import ENDPOINT
from src.measure_internal_anatomy import physical, segment
from src.preprocess import align, load_series, lung_mask, prepare_earlier, write_qc
from src.target_cycle import read, save


OUT = Path("reports/next-validation")
RAW = Path("data/raw/short-ct-pilot")


def download(row, role):
    uid = row["SeriesInstanceUID"]
    folder = RAW / role
    folder.mkdir(parents=True, exist_ok=True)
    if len(list(folder.glob("*.dcm"))) != int(row["ImageCount"]):
        with requests.get(ENDPOINT.replace("getSeries", "getImage"), params={"SeriesInstanceUID": uid},
                          timeout=(15, 60), stream=True) as reply:
            reply.raise_for_status()
            payload = BytesIO()
            for block in reply.iter_content(1024**2):
                if payload.tell() + len(block) > 105_000_000:
                    raise ValueError("Series exceeded bounded transfer allowance")
                payload.write(block)
        with ZipFile(payload) as archive:
            members = [m for m in archive.infolist() if m.filename.endswith(".dcm")]
            if len(members) != int(row["ImageCount"]) or sum(m.file_size for m in members) > 210_000_000:
                raise ValueError("Unexpected CT archive size or instance count")
            for index, member in enumerate(members):
                (folder / f"{index:04}.dcm").write_bytes(archive.read(member))
    offsets = set()
    for file in folder.glob("*.dcm"):
        header = pydicom.dcmread(file, stop_before_pixels=True)
        event, offset = header.get((0x0012,0x0053)), header.get((0x0012,0x0052))
        if event is None or offset is None or str(event.value).upper() != "REGISTRATION":
            raise ValueError("DICOM registration timing is missing")
        offsets.add(float(offset.value))
    if len(offsets) != 1:
        raise ValueError("DICOM slices disagree on the acquisition interval")
    return load_series(folder, uid, row["PatientID"]), offsets.pop()


def main():
    rows = read(OUT / "cmb-lca-pairs.local.json")
    pair = min((row for row in rows if all(str(row[role].get("StudyDesc", "")).upper() == "CT_CHEST"
                and str(row[role].get("SeriesDescription", "")).upper() == "AXIAL" for role in ("earlier","later"))),
               key=lambda row: sum(int(row[role]["FileSize"]) for role in ("earlier","later")))
    size = sum(int(pair[role]["FileSize"]) for role in ("earlier","later"))
    if size > 145_000_000:
        raise ValueError("Catalog estimate exceeds the quoted pilot size")
    manifest = OUT / "short-pilot-protocol.local.json"
    config = dict(pair=pair, split="Engineering feasibility, excluded from forecasting model selection",
                  registration="Existing rigid alignment", catalog_bytes=size,
                  unknown="Treatment, nodule and negative reference status")
    if manifest.exists() and read(manifest) != config:
        raise ValueError("Candidate differs from the frozen engineering pilot")
    save(manifest, config)
    one, two = (download(pair[role], role) for role in ("earlier","later"))
    interval = two[1] - one[1]
    if interval != pair["days"]:
        raise ValueError("DICOM and catalog intervals disagree")
    earlier = prepare_earlier(one[0])
    hu = sitk.GetArrayFromImage(earlier)
    mask = lung_mask(hu)
    actual, covered, _ = align(earlier, two[0], mask)
    valid = mask & covered
    if valid.sum() < 1000:
        raise ValueError("Too little common lung coverage")
    metrics = dict(n=1, days=interval, catalog_bytes=size,
         earlier_native_spacing=one[0].GetSpacing(), later_native_spacing=two[0].GetSpacing(),
         mask_coverage=float(valid.sum()/mask.sum()),
         copy_lung_mae_hu=float(np.abs(hu[valid].clip(-1000, 400)-actual[valid].clip(-1000,400)).mean()))
    save(OUT / "short-pilot-result.json", metrics)
    write_qc(OUT / "short-pilot-registration.png", hu, actual, valid)
    later = sitk.GetImageFromArray(actual)
    later.CopyInformation(earlier)
    first_masks = segment(earlier, OUT / "short-pilot-earlier-segment")
    second_masks = segment(later, OUT / "short-pilot-later-segment")
    for name in first_masks:
        before, after = first_masks[name] & covered, second_masks[name] & covered
        a, b = (physical(earlier, np.argwhere(skeletonize(binary))) for binary in (before, after))
        metrics[name] = dict(recall=float((cKDTree(a).query(b)[0] <= 2).mean()) if len(a) and len(b) else None,
                             precision=float((cKDTree(b).query(a)[0] <= 2).mean()) if len(a) and len(b) else None,
                             dice=float(2*(before & after).sum()/(before.sum()+after.sum())) if before.any() or after.any() else None)
    save(OUT / "short-pilot-result.json", metrics)


if __name__ == "__main__":
    main()
