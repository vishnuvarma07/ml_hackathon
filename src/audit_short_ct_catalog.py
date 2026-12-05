"""Count candidate 60–120 day chest CT pairs from public TCIA metadata."""
from collections import defaultdict
from datetime import date
from itertools import combinations
import json
from pathlib import Path
import urllib.parse
import urllib.request


COLLECTIONS = ("CPTAC-LSCC", "CMB-LCA", "CPTAC-LUAD")
ENDPOINT = "https://services.cancerimagingarchive.net/nbia-api/services/v1/getSeries"


def study_date(row):
    value = row.get("StudyDate") or ""
    try:
        return date.fromisoformat(value[:10].split(" ")[0])
    except ValueError:
        from datetime import datetime
        for pattern in ("%Y%m%d", "%m/%d/%Y"):
            try:
                return datetime.strptime(value[:10], pattern).date()
            except ValueError:
                continue
    return None


def audit(collection):
    url = f"{ENDPOINT}?{urllib.parse.urlencode(dict(Collection=collection, Modality='CT'))}"
    with urllib.request.urlopen(url, timeout=45) as response:
        rows = json.load(response)
    patients = defaultdict(dict)
    for row in rows:
        day = study_date(row)
        description = " ".join(str(row.get(key, "")) for key in
                               ("StudyDesc", "SeriesDescription", "ProtocolName")).lower()
        if (day is None or int(row.get("ImageCount") or 0) < 80
                or not any(term in description for term in ("chest", "thorax", "lung"))
                or any(term in description for term in ("scout", "localizer", "dose report", "coronal", "sagittal"))):
            continue
        patient = row["PatientID"]
        study = row["StudyInstanceUID"]
        current = patients[patient].get(study)
        if current is None or int(row["ImageCount"]) > int(current[1]["ImageCount"]):
            patients[patient][study] = (day, row)
    pairs = []
    for studies in patients.values():
        for (earlier, one), (later, two) in combinations(sorted(studies.values(), key=lambda item: item[0]), 2):
            days = (later - earlier).days
            if 60 <= days <= 120:
                pairs.append(dict(days=days, earlier=one, later=two))
    summary = dict(collection=collection, query=url, ct_series=len(rows),
                   dated_series=sum(study_date(row) is not None for row in rows),
                   candidate_people=len({p["earlier"]["PatientID"] for p in pairs}),
                   candidate_pairs=len(pairs),
                   summed_pair_bytes=sum(int(p[role].get("FileSize") or 0)
                                         for p in pairs for role in ("earlier", "later")),
                   qualification="Text and slice-count prescreen. Full lung coverage, treatment and pairwise labels require verification.")
    return summary, pairs


def main():
    folder = Path("reports/next-validation")
    folder.mkdir(parents=True, exist_ok=True)
    aggregate = []
    for collection in COLLECTIONS:
        try:
            summary, pairs = audit(collection)
            (folder / f"{collection.lower()}-pairs.local.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
        except (ValueError, OSError) as error:
            summary = dict(collection=collection, error=str(error))
        aggregate.append(summary)
        print(json.dumps(summary), flush=True)
    (folder / "catalog-summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
