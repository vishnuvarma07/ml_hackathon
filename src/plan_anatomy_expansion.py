"""Freeze new annual development pairs and independent AirRC reference cases."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import StringIO
from pathlib import Path

import openpyxl
import requests

from src.audit_nlstx import CSV_SHA256, CSV_URL
from src.catalog import DATES, records
from src.data import session, validate
from src.target_cycle import read, save
from src import validate_airrc


MANIFEST = Path("data/manifests/nlstx-anatomy-expansion.json")
OUT = Path("reports/anatomy-expansion")


def annual(known):
    data = requests.get(CSV_URL, timeout=30)
    data.raise_for_status()
    if sha256(data.content).hexdigest() != CSV_SHA256:
        raise ValueError("Published NLSTx annotation digest changed")
    groups = {}
    for row in csv.DictReader(StringIO(data.content.decode("utf-8-sig"))):
        if row["PID"] not in known and row["Abnormality UID"] and row["study_yr"] in ("0", "1"):
            groups.setdefault((row["PID"], row["Abnormality UID"]), []).append(row)
    candidates = {}
    for (pid, _), rows in sorted(groups.items()):
        if sorted(r["study_yr"] for r in rows) == ["0", "1"]:
            candidates.setdefault(pid, sorted(rows, key=lambda r: r["study_yr"]))

    def verify(entry):
        pid, annotations = entry
        with session() as client:
            catalog = {r["SeriesInstanceUID"]: r for r in records(client, "getSeries", Collection="NLST", PatientID=pid)
                       if str(r["PatientID"]) == pid and r["Modality"] == "CT"}
        scans = []
        for time_point, annotation in zip(DATES, annotations):
            uid = annotation["seriesinstanceuids"]
            row = catalog.get(uid)
            if (not row or str(row.get("StudyDate", ""))[:10] != DATES[time_point]
                    or int(row.get("ImageCount") or 0) < 40 or int(row.get("FileSize") or 0) <= 0):
                return None
            scans.append(dict(time_point=time_point, series_id=uid, study_id=row["StudyInstanceUID"],
                              date=row["StudyDate"], images=int(row["ImageCount"]), bytes=int(row["FileSize"])))
        return dict(patient_id=pid, scans=scans, split="train", pairing_status="exact_published_same_nodule",
                    preprocessing_status="pending")

    ordered = sorted(candidates.items(), key=lambda item: sha256(f"anatomy:{item[0]}".encode()).digest())
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for row in pool.map(verify, ordered[:24]) if row][:6]
    if not rows:
        raise ValueError("No newly verified annual scans")
    validate(rows)
    save(MANIFEST, rows)
    return rows


def airrc(known, series):
    path = OUT / "airrc-plan.local.json"
    prior = read(validate_airrc.OUT / "plan.local.json")
    candidates = openpyxl.load_workbook(validate_airrc.RAW / "metadata.xlsx", read_only=True).active
    with validate_airrc.labels_zip() as archive:
        names = set(archive.namelist())
    labels = {str(r[1]): str(r[3]) for r in list(candidates.values)[1:]
              if r[-1] == "Non-Contrast" and f"labelsTr/{r[1]}.nii.gz" in names}
    reply = requests.get(validate_airrc.ENDPOINT, params={"Collection":"LIDC-IDRI", "Modality":"CT"}, timeout=45)
    reply.raise_for_status()
    chosen = []
    used = known | {prior["source_patient"], prior["metadata_patient"]}
    for row in sorted(reply.json(), key=lambda r: int(r.get("FileSize") or 0)):
        uid = row["SeriesInstanceUID"]
        if (uid not in labels or uid in series or uid == prior["series_uid"] or row["PatientID"] in used
                or labels[uid] in used or not 0 < int(row.get("FileSize") or 0) <= validate_airrc.LIMIT):
            continue
        chosen.append(dict(series_uid=uid, source_patient=row["PatientID"], metadata_patient=labels[uid],
                           expected_instances=int(row["ImageCount"]), catalog_bytes=int(row["FileSize"]),
                           max_transfer_bytes=validate_airrc.LIMIT,
                           url=validate_airrc.ENDPOINT.replace("getSeries","getImage"), split="anatomy-validation"))
        used.update((row["PatientID"], labels[uid]))
        if len(chosen) == 3:
            break
    if not chosen:
        raise ValueError("No new AirRC reference cases")
    save(path, chosen)
    return chosen


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    known, series = set(), set()
    for path in MANIFEST.parent.glob("*.json"):
        rows = read(path)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if isinstance(row, dict) and "patient_id" in row:
                known.add(str(row["patient_id"]))
                series.update(s["series_id"] for s in row.get("scans", []) if "series_id" in s)
    annual_rows = read(MANIFEST) if MANIFEST.exists() else annual(known)
    airrc_path = OUT / "airrc-plan.local.json"
    airrc_rows = read(airrc_path) if airrc_path.exists() else airrc(known, series)
    aggregate = dict(annual_pairs=len(annual_rows),
                     annual_catalog_bytes=sum(s["bytes"] for r in annual_rows for s in r["scans"]),
                     airrc_cases=len(airrc_rows), airrc_catalog_bytes=sum(r["catalog_bytes"] for r in airrc_rows))
    save(OUT / "plan-summary.json", aggregate)
    print(aggregate, flush=True)


if __name__ == "__main__":
    main()
