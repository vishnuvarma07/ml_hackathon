"""Build a bounded NLST download plan and fetch only approved series."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import stat
import tempfile
from threading import Lock, local
import time
import zipfile

import requests

ROOT = Path("data")
PLAN = ROOT / "manifests/pilot.json"
API = "https://nlst.cancerimagingarchive.net/nbia-api"
CSV = "https://zenodo.org/records/16792855/files/nodule_location_globAttCRNN.csv"
MD5 = "4aa7f52179cbe9c87e4b9dfcc2c8918b"
LIMIT = 2 * 1024**3
MAX_PATIENTS = 1200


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


def plan(count, seed, output=PLAN, base=None, limit=LIMIT):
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
    if not 0 < total <= limit:
        raise ValueError("Catalog estimate exceeds the selected download cap")
    save(output, pairs)
    print(f"{len(pairs)} patients, {2 * len(pairs)} series, {total:,} catalog bytes ({total / 1024**3:.2f} GiB)")
    pending = sum(scan["bytes"] for pair in pairs for scan in pair["scans"]
                  if not (ROOT / "raw" / scan["series_id"]).exists())
    print(f"Not yet present: {pending:,} catalog bytes ({pending / 1024**3:.2f} GiB)")
    print(rf".\.venv\Scripts\python.exe -m src.data download --approve --manifest {output} --max-gib {limit // 1024**3}")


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


def download(manifest=PLAN, limit=LIMIT, workers=1):
    pairs = json.loads(manifest.read_text(encoding="utf-8"))
    validate(pairs)
    scans = [scan for pair in pairs for scan in pair["scans"]]
    if (not 3 <= len(pairs) <= MAX_PATIENTS or any(scan["bytes"] <= 0 for scan in scans)
            or sum(scan["bytes"] for scan in scans) > limit):
        raise ValueError("Manifest exceeds selected cohort size or byte cap")
    raw = ROOT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pending = []
    for scan in scans:
        destination = raw / scan["series_id"]
        if not destination.exists():
            pending.append(scan)
        elif len(list(destination.glob("*.dcm"))) != scan["images"]:
            raise ValueError("An existing series directory has an unexpected slice count")
    required = sum(scan["bytes"] for scan in pending) + workers * max(scan["bytes"] for scan in scans)
    if pending and shutil.disk_usage(raw).free < required:
        raise ValueError("Insufficient space for the missing scans and temporary ZIP files")
    print(f"{len(scans) - len(pending)}/{len(scans)} series already present", flush=True)
    transferred = 0
    mutex = Lock()
    connections = local()

    def fetch(scan):
        nonlocal transferred
        uid = scan["series_id"]
        destination = raw / uid
        with tempfile.TemporaryDirectory(dir=raw) as tmp:
            tmp = Path(tmp)
            archive = tmp / "series.zip"
            if not hasattr(connections, "client"):
                connections.client = session()
            with connections.client.get(API + "/services/v2/getImage", params={"SeriesInstanceUID": uid},
                            stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with archive.open("wb") as output:
                    for block in response.iter_content(1024 * 1024):
                        with mutex:
                            transferred += len(block)
                            if transferred > limit:
                                raise ValueError("Transfer exceeded selected byte cap")
                        output.write(block)
            extracted = tmp / "dicom"
            extracted.mkdir()
            with zipfile.ZipFile(archive) as source:
                members = [entry for entry in source.infolist() if not entry.is_dir()
                           and not stat.S_ISLNK(entry.external_attr >> 16)
                           and Path(entry.filename).suffix.lower() == ".dcm"]
                if len(members) != scan["images"] or sum(m.file_size for m in members) > 2 * scan["bytes"]:
                    raise ValueError("Unexpected DICOM count or expanded size")
                for index, member in enumerate(members):
                    with source.open(member) as data, (extracted / f"{index:04}.dcm").open("wb") as out:
                        shutil.copyfileobj(data, out)
            extracted.rename(destination)

    def retry(scan):
        for attempt in range(3):
            try:
                fetch(scan)
                return
            except (requests.RequestException, zipfile.BadZipFile) as error:
                if attempt == 2:
                    raise
                if isinstance(error, requests.HTTPError) and error.response.status_code == 401:
                    if hasattr(connections, "client"):
                        connections.client.close()
                        del connections.client
                time.sleep(2 ** attempt)

    failures = 0
    ready = len(scans) - len(pending)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(retry, scan) for scan in pending]
        for task in as_completed(tasks):
            try:
                task.result()
                ready += 1
                print(f"Downloaded and verified {ready}/{len(scans)} series", flush=True)
            except (requests.RequestException, zipfile.BadZipFile, OSError, ValueError) as error:
                failures += 1
                print(f"Series download failed ({type(error).__name__})", flush=True)
    if failures:
        raise RuntimeError(f"{failures} series failed. Rerun to resume missing series.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "download"])
    parser.add_argument("--patients", type=int, default=6)
    parser.add_argument("--max-gib", type=int, choices=(2, 4, 8, 12, 24, 32, 192), default=2)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--approve", action="store_true")
    parser.add_argument("--manifest", type=Path, default=PLAN)
    parser.add_argument("--extend-from", type=Path)
    args = parser.parse_args()
    limit = args.max_gib * 1024**3
    if args.action == "plan":
        if not 3 <= args.patients <= MAX_PATIENTS:
            parser.error(f"--patients must be between 3 and {MAX_PATIENTS}")
        plan(args.patients, args.seed, args.manifest, args.extend_from, limit)
    elif args.approve:
        download(args.manifest, limit, args.workers)
    else:
        parser.error("Review the plan and rerun with --approve")
