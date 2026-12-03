"""Demo case store: one directory per case under <data_dir>/cases/<case_id>/.

See docs/integration-contract.md for the case.json schema.
"""
import json
from pathlib import Path
import re

import numpy as np

from .volumes import Volume, VolumeError, describe, make_volume, offset_on, read_npz

CASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
SCAN_KINDS = ("earlier", "predicted", "actual", "baseline")
MASK_KINDS = ("lung", "covered")
COPY_LOW, COPY_HIGH = -1000, 400   # Kai's clip range for the copy baseline and forecasts


class CaseError(LookupError):
    """Unknown case or malformed case.json."""


class CaseStore:
    def __init__(self, data_dir: Path):
        self.root = data_dir / "cases"

    def ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir()
                      if CASE_ID.match(p.name) and (p / "case.json").is_file())

    def directory(self, case_id: str) -> Path:
        if not CASE_ID.match(case_id) or not (self.root / case_id / "case.json").is_file():
            raise CaseError(f"Unknown case '{case_id}'")
        return self.root / case_id

    def manifest(self, case_id: str) -> dict:
        path = self.directory(case_id) / "case.json"
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise CaseError(f"case.json for '{case_id}' is unreadable: {error}") from error
        if manifest.get("contract_version") != 1 or "earlier" not in manifest.get("volumes", {}):
            raise CaseError(f"case.json for '{case_id}' must have contract_version 1 and volumes.earlier")
        return manifest

    def _ref_volume(self, case_id: str, ref: dict) -> Volume:
        file = (self.directory(case_id) / ref["file"]).resolve()
        if self.directory(case_id).resolve() not in file.parents:
            raise VolumeError("Volume path must stay inside the case directory")
        return read_npz(file, ref.get("key", "hu"))

    def live_prediction(self, case_id: str) -> tuple[Path, dict] | None:
        folder = self.directory(case_id) / "predictions"
        meta = folder / "latest.json"
        if not meta.is_file() or not (folder / "latest.npz").is_file():
            return None
        return folder / "latest.npz", json.loads(meta.read_text(encoding="utf-8"))

    def prediction_ref(self, case_id: str) -> tuple[Volume, dict] | None:
        """Most recent live run wins over a precomputed forecast listed in case.json."""
        live = self.live_prediction(case_id)
        if live:
            return read_npz(live[0], "hu"), live[1]
        ref = self.manifest(case_id)["volumes"].get("predicted")
        if not ref:
            return None
        provenance = {"source": "precomputed", **ref.get("provenance", {})}
        return self._ref_volume(case_id, ref), provenance

    def volume(self, case_id: str, kind: str) -> tuple[Volume, dict]:
        manifest = self.manifest(case_id)
        volumes, masks = manifest["volumes"], manifest.get("masks", {})
        provenance: dict = {}
        if kind == "earlier":
            volume = self._ref_volume(case_id, volumes["earlier"])
        elif kind == "actual":
            if "actual" not in volumes:
                raise VolumeError("This case has no follow-up scan")
            volume = self._ref_volume(case_id, volumes["actual"])
        elif kind == "predicted":
            found = self.prediction_ref(case_id)
            if found is None:
                raise VolumeError("No prediction exists for this case yet")
            volume, provenance = found
        elif kind == "baseline":
            earlier = self._ref_volume(case_id, volumes["earlier"])
            volume = make_volume(np.clip(earlier.data, COPY_LOW, COPY_HIGH), earlier.spacing_xyz,
                                 earlier.origin_xyz, earlier.direction_xyz)
            provenance = {"source": "copy_baseline",
                          "note": "Earlier scan clipped to [-1000, 400] HU. Not a prediction."}
        elif kind in MASK_KINDS:
            if kind not in masks:
                raise VolumeError(f"This case has no '{kind}' mask")
            volume = self._ref_volume(case_id, masks[kind])
            if volume.data.dtype != bool:
                volume = make_volume(volume.data > 0, volume.spacing_xyz, volume.origin_xyz,
                                     volume.direction_xyz)
        else:
            raise CaseError(f"Unknown volume kind '{kind}'")
        reference = self._ref_volume(case_id, volumes["earlier"])
        return volume, {**describe(volume, offset_on(reference, volume, kind)), "provenance": provenance}

    def summary(self, case_id: str) -> dict:
        manifest = self.manifest(case_id)
        return {"case_id": case_id, "label": manifest.get("label", case_id),
                "synthetic": bool(manifest.get("synthetic", False))}

    def detail(self, case_id: str) -> dict:
        manifest = self.manifest(case_id)
        available, errors = {}, {}
        kinds = [*SCAN_KINDS, *(k for k in MASK_KINDS if k in manifest.get("masks", {}))]
        for kind in kinds:
            if kind == "actual" and "actual" not in manifest["volumes"]:
                continue
            if kind == "predicted" and self.prediction_ref_exists(case_id, manifest) is False:
                continue
            try:
                available[kind] = self.volume(case_id, kind)[1]
            except (VolumeError, OSError) as error:
                errors[kind] = str(error)
        return {
            **self.summary(case_id),
            "description": manifest.get("description", ""),
            "reference": available.get("earlier"),
            "volumes": available,
            "volume_errors": errors,
            "measured_metrics": manifest.get("measured_metrics"),
        }

    def prediction_ref_exists(self, case_id: str, manifest: dict) -> bool:
        return bool(self.live_prediction(case_id) or manifest["volumes"].get("predicted"))
