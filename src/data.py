"""Build a bounded NLST download plan and fetch only approved series."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
import zipfile

import requests

ROOT = Path("data")
PLAN = ROOT / "manifests/pilot.json"
API = "https://nlst.cancerimagingarchive.net/nbia-api"
CSV = "https://zenodo.org/records/16792855/files/nodule_location_globAttCRNN.csv"
MD5 = "4aa7f52179cbe9c87e4b9dfcc2c8918b"
LIMIT = 2 * 1024**3


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def session():
    client = requests.Session()
    response = client.post(API + "/oauth/token", timeout=30, data={
        "username": "nbia_guest", "password": "", "client_id": "NBIA",
        "grant_type": "password",
    })
    response.raise_for_status()
    client.headers["Authorization"] = "Bearer " + response.json()["access_token"]
    return client


def plan(count, seed, output=PLAN, base=None):
    if base and base.resolve() == output.resolve():
        raise ValueError("Use a distinct output path to preserve the frozen base manifest")
    existing = json.loads(base.read_text(encoding="utf-8")) if base else []
    validate(existing)
    if len(existing) >= count:
        raise ValueError("Expanded cohort must be larger than its frozen base")
    prior = {pair["patient_id"] for pair in existing}
    response = requests.get(CSV, timeout=30)
    response.raise_for_status()
    if hashlib.md5(response.content).hexdigest() != MD5:
        raise ValueError("Zenodo CSV checksum changed")
    candidates = {}
    for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))):
        if row["Time"] in ("T0", "T1"):
            candidates.setdefault(row["PatientID"], {}).setdefault(row["Time"], set()).add(row["series"])
    client = session()
    pairs = []
    skipped = 0
    checked = 0
    for patient, visits in sorted(candidates.items()):
        if patient in prior or set(visits) != {"T0", "T1"}:
            continue
        if checked >= count + 40:
            break
        checked += 1
        result = client.get(API + "/services/v2/getSeries", timeout=30,
                            params={"Collection": "NLST", "PatientID": patient})
        result.raise_for_status()
        records = result.json()
        if isinstance(records, dict):
            records = records["value"]
        by_uid = {row["SeriesInstanceUID"]: row for row in records
                  if row["PatientID"] == patient and row["Collection"] == "NLST"
                  and row["Modality"] == "CT" and int(row["ImageCount"]) >= 40}
        selected = []
        for time in ("T0", "T1"):
            matches = sorted(visits[time] & by_uid.keys())
            if len(matches) != 1:
                break
            row = by_uid[matches[0]]
            selected.append(dict(time_point=time, series_id=matches[0], study_id=row["StudyInstanceUID"],
                                 date=row["StudyDate"], images=int(row["ImageCount"]),
                                 bytes=int(row["FileSize"])))
        if len(selected) != 2 or selected[0]["study_id"] == selected[1]["study_id"] or selected[0]["date"] >= selected[1]["date"]:
            skipped += 1
            continue
        pairs.append(dict(patient_id=patient, scans=selected, pairing_status="metadata_matched",
                          preprocessing_status="pending"))
        if len(pairs) + len(existing) == count:
            break
    if len(pairs) + len(existing) != count:
        raise ValueError(f"Only {len(pairs)} unambiguous pairs found, skipped {skipped}")
    ranked = sorted(pairs, key=lambda p: hashlib.sha256(f'{seed}:{p["patient_id"]}'.encode()).digest())
    holdout_count = max(1, count // 5)
    for split in ("test", "val"):
        needed = max(0, holdout_count - sum(pair["split"] == split for pair in existing))
        for _ in range(needed):
            ranked.pop(0)["split"] = split
    for pair in ranked:
        pair["split"] = "train"
    pairs = existing + pairs
    validate(pairs)
    total = sum(scan["bytes"] for pair in pairs for scan in pair["scans"])
    if not 0 < total <= LIMIT:
        raise ValueError("Catalog estimate exceeds the 2 GiB pilot cap")
    save(output, pairs)
    print(f"{len(pairs)} patients, {2 * len(pairs)} series, {total:,} catalog bytes ({total / 1024**3:.2f} GiB)")
    pending = sum(scan["bytes"] for pair in pairs for scan in pair["scans"]
                  if not (ROOT / "raw" / scan["series_id"]).exists())
    print(f"Not yet present: {pending:,} catalog bytes ({pending / 1024**3:.2f} GiB)")
    print(rf".\.venv\Scripts\python.exe -m src.data download --approve --manifest {output}")


def validate(pairs):
    patients = set()
    series = set()
    for pair in pairs:
        if pair["patient_id"] in patients or pair["split"] not in {"train", "val", "test"}:
            raise ValueError("Duplicate patient or invalid split")
        patients.add(pair["patient_id"])
        if [s["time_point"] for s in pair["scans"]] != ["T0", "T1"]:
            raise ValueError("Expected one T0/T1 pair per patient")
        for scan in pair["scans"]:
            uid = scan["series_id"]
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", uid) or uid in series:
                raise ValueError("Invalid or duplicate series UID")
            series.add(uid)


def download(manifest=PLAN):
    pairs = json.loads(manifest.read_text(encoding="utf-8"))
    validate(pairs)
    scans = [scan for pair in pairs for scan in pair["scans"]]
    if (not 3 <= len(pairs) <= 12 or any(scan["bytes"] <= 0 for scan in scans)
            or sum(scan["bytes"] for scan in scans) > LIMIT):
        raise ValueError("Pilot exceeds allowed size")
    raw = ROOT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    client = session()
    transferred = 0
    for scan in scans:
        uid = scan["series_id"]
        destination = raw / uid
        if destination.exists():
            if len(list(destination.glob("*.dcm"))) != scan["images"]:
                raise ValueError(f"Incomplete existing series directory: {destination}")
            continue
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            tmp = Path(tmp)
            archive = tmp / "series.zip"
            with client.get(API + "/services/v2/getImage", params={"SeriesInstanceUID": uid},
                            stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with archive.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        transferred += len(block)
                        if transferred > LIMIT:
                            raise ValueError("Transfer exceeded 2 GiB cap")
                        output.write(block)
            extracted = tmp / "dicom"
            extracted.mkdir()
            with zipfile.ZipFile(archive) as source:
                members = [entry for entry in source.infolist() if not entry.is_dir()
                           and not stat.S_ISLNK(entry.external_attr >> 16)
                           and Path(entry.filename).suffix.lower() == ".dcm"]
                if len(members) != scan["images"] or sum(m.file_size for m in members) > LIMIT:
                    raise ValueError("Unexpected DICOM count or expanded size")
                for index, member in enumerate(members):
                    with source.open(member) as data, (extracted / f"{index:04}.dcm").open("wb") as out:
                        shutil.copyfileobj(data, out)
            extracted.rename(destination)
        print(f"Downloaded series with {scan['images']} slices", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "download"])
    parser.add_argument("--patients", type=int, choices=range(3, 13), default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--manifest", type=Path, default=PLAN)
    parser.add_argument("--extend-from", type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        plan(args.patients, args.seed, args.manifest, args.extend_from)
    elif args.approve:
        download(args.manifest)
    else:
        parser.error("Review the plan and rerun with --approve")
