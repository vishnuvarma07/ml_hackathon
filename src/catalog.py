"""Build a frozen broad NLST cohort using public screening-year metadata."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path
from threading import local
import time

import requests

from .data import API, ROOT, save, session, validate

DATES = {"T0": "1999-01-02", "T1": "2000-01-02"}


def records(client, endpoint, **params):
    for attempt in range(3):
        try:
            response = client.get(f"{API}/services/v2/{endpoint}", params=params, timeout=90)
            response.raise_for_status()
            payload = response.json()
            return payload["value"] if isinstance(payload, dict) else payload
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def matching_pair(patient, visits, client):
    rows = records(client, "getSeries", Collection="NLST", PatientID=patient)
    by_time = defaultdict(list)
    for row in rows:
        date = str(row.get("StudyDate") or "")[:10]
        description = str(row.get("SeriesDescription") or "").split(",")
        if (row["PatientID"] != patient or row["Collection"] != "NLST" or row["Modality"] != "CT"
                or not 40 <= int(row.get("ImageCount") or 0) <= 350
                or int(row.get("FileSize") or 0) <= 0 or len(description) < 7
                or description[1].strip().upper() != "OPA" or not description[4].strip()):
            continue
        for visit, study in visits.items():
            if row["StudyInstanceUID"] == study and date == DATES[visit] and description[0] == visit[-1]:
                try:
                    thickness = float(description[6])
                except ValueError:
                    continue
                if 0.5 <= thickness <= 3.0:
                    by_time[visit].append((row, description[4].strip().upper(), thickness))
    pairs = [(a, b) for a, b in product(by_time["T0"], by_time["T1"])
             if a[1] == b[1] and abs(a[2] - b[2]) <= 0.5]
    if not pairs:
        return None
    selected = min(pairs, key=lambda pair: (abs(pair[0][2] - pair[1][2]),
                   max(pair[0][2], pair[1][2]),
                   pair[0][0]["SeriesInstanceUID"], pair[1][0]["SeriesInstanceUID"]))
    scans = []
    for visit, (row, kernel, thickness) in zip(DATES, selected):
        scans.append(dict(time_point=visit, series_id=row["SeriesInstanceUID"],
                          study_id=row["StudyInstanceUID"], date=row["StudyDate"],
                          images=int(row["ImageCount"]), bytes=int(row["FileSize"]),
                          kernel=kernel, slice_thickness_mm=thickness))
    return dict(patient_id=patient, scans=scans, pairing_status="catalog_protocol_matched",
                preprocessing_status="pending")


def plan(count, seed, base, output, max_gib):
    if output.resolve() == base.resolve() or output.exists():
        raise ValueError("Use a new destination for the frozen manifest")
    original = json.loads(base.read_text(encoding="utf-8"))
    validate(original)
    if count <= len(original):
        raise ValueError("Expanded cohort must be larger than the frozen base")
    existing = {r["patient_id"] for r in original}
    with session() as client:
        studies = records(client, "getPatientStudy", Collection="NLST")
    index = defaultdict(lambda: defaultdict(set))
    for row in studies:
        date = str(row.get("StudyDate") or "")[:10]
        if date in DATES.values() and row["PatientID"] not in existing:
            index[row["PatientID"]][date].add(row["StudyInstanceUID"])
    candidates = [(pid, {t: next(iter(dates[d])) for t, d in DATES.items()})
                  for pid, dates in index.items() if all(len(dates.get(d, ())) == 1 for d in DATES.values())]
    candidates.sort(key=lambda entry: hashlib.sha256(f"catalog:{seed}:{entry[0]}".encode()).digest())
    state = local()

    def inspect(entry):
        if not hasattr(state, "client"):
            state.client = session()
        return matching_pair(*entry, state.client)

    added = []
    needed = count - len(original)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for offset in range(0, len(candidates), 48):
            for row in workers.map(inspect, candidates[offset:offset + 48]):
                if row is not None:
                    added.append(row)
            print(f"Metadata checked {min(offset + 48, len(candidates)):,}; matched "
                  f"{min(len(added), needed):,}/{needed:,} new patients", flush=True)
            if len(added) >= needed:
                break
    added = added[:needed]
    if len(added) != needed:
        raise ValueError("Catalog did not provide enough comparable pairs")
    ranked = sorted(added, key=lambda row: hashlib.sha256(
                    f"split:{seed}:{row['patient_id']}".encode()).digest())
    for split in ("test", "val"):
        required = max(0, count // 5 - sum(r["split"] == split for r in original))
        for _ in range(required):
            ranked.pop(0)["split"] = split
    for row in ranked:
        row["split"] = "train"
    pairs = original + added
    validate(pairs)
    scans = [scan for row in pairs for scan in row["scans"]]
    total = sum(scan["bytes"] for scan in scans)
    missing = sum(scan["bytes"] for scan in scans if not (ROOT / "raw" / scan["series_id"]).is_dir())
    if total > max_gib * 1024**3:
        raise ValueError(f"Catalog size {total / 1024**3:.2f} GiB exceeds the chosen cap")
    save(output, pairs)
    print(f"{len(pairs)} patients and {len(scans)} series; total={total / 1024**3:.2f} GiB; "
          f"transfer estimate={missing / 1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", type=int, required=True)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--max-gib", type=int, required=True)
    args = parser.parse_args()
    plan(args.patients, args.seed, args.base, args.manifest, args.max_gib)
