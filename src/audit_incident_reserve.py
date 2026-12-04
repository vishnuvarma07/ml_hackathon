"""Inventory confirmed new lesions and verify the untouched later-visit pairs."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import local

from src.catalog import records
from src.data import session, validate
from src.evaluate_published_nodules import workbook
from src.target_cycle import ROOT, read, save


def main():
    root = Path("data/manifests")
    seen, training, test = set(), set(), set()
    for path in root.glob("*.json"):
        entries = read(path)
        if not isinstance(entries,list):
            continue
        for row in entries:
            if not isinstance(row,dict) or "patient_id" not in row:
                continue
            pid = str(row["patient_id"])
            seen.add(pid)
            if row.get("split")=="train":
                training.add(pid)
            elif row.get("split")=="test":
                test.add(pid)
    marks = Counter((str(r["pid"]),r["study_yr"]) for r in workbook("pointannotations_all_dicomslices_pnl")
                    if r["pseudo_nl"]==0)
    pairs = {}
    for row in workbook("regpairs_all"):
        earlier,later = row["study_yr_b"],row["study_yr"]
        patient = str(row["pid"])
        if (earlier,later) not in ((0,1),(1,2)) or not marks[patient,later]:
            continue
        key = patient,earlier,later
        if key in pairs:
            raise ValueError("Ambiguous published patient/visit pair")
        pairs[key] = row
    summaries = {}
    for earlier,later in ((0,1),(1,2)):
        patients = {pid for pid,b,f in pairs if (b,f)==(earlier,later)}
        summaries[f"T{earlier}_T{later}"] = dict(confirmed_positive_patients=len(patients),
                outside_existing_manifests=len(patients-seen),
                known_training_without_test_overlap=len((patients&training)-test))
    state = local()

    def inspect(key):
        pid,_,_ = key
        row = pairs[key]
        if not hasattr(state,"client"):
            state.client = session()
        series = {r["SeriesInstanceUID"]:r for r in records(state.client,"getSeries",Collection="NLST",PatientID=pid)
                  if str(r["PatientID"])==pid and r["Modality"]=="CT"}
        scans = []
        for t, suffix in enumerate(("b","fu")):
            uid = row[f"SeriesInstanceUID_{suffix}"]
            scan = series.get(uid)
            if (not scan or scan["StudyInstanceUID"]!=row[f"StudyInstanceUID_{suffix}"]
                    or int(scan.get("ImageCount") or 0)<40 or int(scan.get("FileSize") or 0)<=0):
                return None
            scans.append(dict(time_point=f"T{t}",nlst_screen_year=t+1,series_id=uid,
                              study_id=scan["StudyInstanceUID"],date=scan["StudyDate"],
                              images=int(scan["ImageCount"]),bytes=int(scan["FileSize"])))
        return dict(patient_id=pid,split="test",scans=scans,pairing_status="exact_tcia_incident_pair",
                    preprocessing_status="pending",published_positive_points=marks[pid,2])
    unused = sorted(k for k in pairs if k[1:]==(1,2) and k[0] not in seen)
    with ThreadPoolExecutor(4) as pool:
        verified = [r for r in pool.map(inspect,unused) if r]
    validate(verified)
    path = root/"tcia-incident-t1-t2-reserved.json"
    if path.exists():
        raise ValueError("The untouched incident cohort is already frozen")
    save(path,verified)
    scores = read(Path("reports/published-nodule-reserve/metrics.json"))
    detector = read(Path("reports/published-nodule-reserve/detector.json"))
    result = dict(inventory=summaries,
                  reserved=dict(exact_pairs=len(verified),
                                points=sum(r["published_positive_points"] for r in verified),
                                archive_gib=sum(s["bytes"] for r in verified for s in r["scans"])/2**30,
                                manifest=str(path)),
                  published_scan_level_negative_labels=0,
                  baseline=dict(patients=scores["scored_patients"],reduction_percent=scores["reduction_percent"],
                                detector=detector["localized_matches"],points=detector["eligible_points"]),
                  blocker="Selected positive findings only. No adjudicated no-incident scans or exhaustive finding reference available.")
    save(ROOT/"incident-label-audit.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
