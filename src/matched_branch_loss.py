"""Matched stable-branch loss ablation on the frozen annual validation protocol."""
from pathlib import Path
import sys

import numpy as np
import torch

from src import selective_branch_trial as selective
from src import validate_branch_alignment as replay
from src import report_branch_alignment as visuals
from src.target_cycle import paired, read, save

ROOT = Path("reports/stable-loss-matched")
SOURCE = selective.OUT
ARMS = {"control": 0.0, "preservation": selective.WEIGHT}
digest = selective.branch.digest


def freeze():
    protocol = read(SOURCE / "protocol.json")
    train, validation = protocol["train"], protocol["validation"]
    assert len(train) == 18 and len(validation) == 8
    patients = [str(c["patient_id"]) for c in train + validation]
    series = [s["series_id"] for c in train + validation for s in c["scans"]]
    assert len(set(patients)) == len(patients) and len(set(series)) == len(series)
    for path in selective.NEW.parent.glob("*.json"):
        rows = read(path)
        if isinstance(rows, list):
            for case in rows:
                if isinstance(case, dict) and "patient_id" in case and (
                    case.get("split") == "test" or path.stem.startswith(
                        ("nlstx-confirmation", "tcia-incident", "published-nodule")
                    )
                ):
                    assert str(case["patient_id"]) not in patients, path
                    assert not set(series).intersection(s["series_id"] for s in case.get("scans", [])), path
    assert protocol["start_sha256"] == digest(selective.resolution.PRIOR)
    assert (protocol["seed"], protocol["steps"]) == (replay.SEED, replay.STEPS)
    training = []
    for i in range(1, 19):
        folder = SOURCE / f"train-{i:02}"
        qc = read(folder / "qc.json")
        assert qc["eligible"] and qc["sha256"] == digest(folder / "arrays.npz")
        training.append(qc)
    volume_hashes = {}
    for path in sorted(replay.BASE.rglob("*.nii.gz")):
        volume_hashes[str(path)] = digest(path)
    frozen = dict(protocol=protocol, training=training, volume_hashes=volume_hashes,
                  losses=ARMS, optimizer="AdamW lr=5e-5, batch=1, bfloat16",
                  archived_scores=digest(replay.BASE / "patients.local.json"),
                  scoring_code={str(p): digest(p) for p in (
                      Path(replay.__file__), Path(selective.branch.__file__),
                      Path("src/measure_internal_anatomy.py"), Path(selective.__file__),
                  )},
                  scoring="Peripheral centerline recall and precision within 2 mm; peripheral Dice; overall coverage HU MAE")
    path = ROOT / "protocol.local.json"
    if path.exists() and read(path) != frozen:
        raise ValueError("Frozen protocol drift")
    save(path, frozen)
    return protocol


def compare():
    first, second = (read(ROOT / arm / "forecast.local.json") for arm in ARMS)
    same_cases = {}
    for x, y in zip(first, second, strict=True):
        assert x["case"] == y["case"]
        if "metrics" in x and "metrics" in y:
            assert all(x["metrics"][key] == y["metrics"][key] for key in replay.CONTROLS)
            same_cases[x["case"]] = dict(x["metrics"], control=x["metrics"]["candidate"],
                                        preservation=y["metrics"]["candidate"])
    results = {}
    methods = (*ARMS, *replay.CONTROLS, "Actual fine")
    for structure, metrics in (("airways", ("recall", "precision", "dice")),
                               ("vessels", ("recall", "precision", "dice")),
                               ("HU", ("mae_hu",))):
        for metric in metrics:
            def value(scores, method):
                row = scores[method]
                return row["overall"][metric] if structure == "HU" else row["peripheral"][structure][metric]
            common = {i: scores for i, scores in same_cases.items()
                      if all(value(scores, method) is not None for method in methods)}
            values = {name: np.array([value(scores, name) for scores in common.values()]) for name in methods}
            direction = -1 if structure == "HU" else 1
            gains = {ref: direction * (values["preservation"] - values[ref])
                     for ref in ("control", "Copy-forward fine")}
            results[f"{structure} {metric}"] = dict(n=len(common),
                means={name: float(a.mean()) for name, a in values.items() if a.size},
                gain={ref: paired(delta) for ref, delta in gains.items() if delta.size})
            save(ROOT / f"{structure}-{metric}.local.json",
                 {ref: dict(zip(common, delta.tolist(), strict=True)) for ref, delta in gains.items()})
    save(ROOT / "aggregate.json", results)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    protocol = freeze()
    print(f"Frozen 18 training and 8 validation pairs on {torch.cuda.get_device_name()}", flush=True)
    if sys.argv[1] == "train":
        for arm, weight in ARMS.items():
            folder = ROOT / arm
            folder.mkdir(exist_ok=True)
            print(f"Training {arm}", flush=True)
            selective.fit(protocol, output=folder, cache=SOURCE, preservation_weight=weight)
    else:
        for arm in ARMS:
            folder = ROOT / arm
            replay.OUT = visuals.OUT = folder
            checkpoint = folder / "checkpoint.pt"
            assert digest(checkpoint) == read(folder / "training.json")["checkpoint_sha256"]
            print(f"Scoring {arm}", flush=True)
            model = selective.load_model(checkpoint, selective.resolution.DEVICE)
            replay.evaluate(protocol, model)
        compare()
        visuals.examples(read(ROOT / "preservation" / "forecast.local.json"),
                         validation=protocol["validation"], matched_control=ROOT / "control")


if __name__ == "__main__":
    main()
