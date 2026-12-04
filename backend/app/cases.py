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
MESH_KINDS = ("earlier", "predicted", "actual")
COPY_LOW, COPY_HIGH = -1000, 400   # Kai's clip range for the copy baseline and forecasts
MAX_MESH_BYTES = 200 * 2**20
MAX_POINTS = 500
# Allowlisted anatomy layers: id -> (display label, default geometry). Add new ids explicitly.
LAYERS = {
    "lung_surface": ("Lung surface", "mesh"),
    "airways": ("Airways", "mesh"),
    "pulmonary_vessels": ("Pulmonary vessels", "mesh"),
    "nodule_markers": ("Verified nodule markers", "points"),
    "ribs_spine": ("Ribs and spine", "mesh"),
}
PROVENANCE_KEYS = ("segmentation", "checkpoint_sha256", "forecast_revision", "derived_from", "note")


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

    def layer_catalog(self, manifest: dict) -> dict[str, dict[str, dict]]:
        """{role: {layer_id: ref}}. Legacy `meshes` entries appear as the lung_surface layer."""
        catalog: dict[str, dict[str, dict]] = {}
        for role, ref in manifest.get("meshes", {}).items():
            if role in MESH_KINDS and ref:
                catalog.setdefault(role, {})["lung_surface"] = ref
        for role, layers in manifest.get("layers", {}).items():
            if role not in MESH_KINDS or not isinstance(layers, dict):
                continue
            for layer_id, ref in layers.items():
                if layer_id in LAYERS and isinstance(ref, dict) and ref.get("file"):
                    catalog.setdefault(role, {})[layer_id] = ref
        return catalog

    def layer(self, case_id: str, kind: str, layer_id: str) -> tuple[Path, dict]:
        """One anatomy asset (binary PLY mesh or JSON points) in LPS millimetres."""
        if kind not in MESH_KINDS:
            raise CaseError(f"Unknown scan role '{kind}'")
        if layer_id not in LAYERS:
            raise CaseError(f"Unknown layer '{layer_id}'")
        label, default_geometry = LAYERS[layer_id]
        ref = self.layer_catalog(self.manifest(case_id)).get(kind, {}).get(layer_id)
        role_name = {"earlier": "baseline", "predicted": "forecast", "actual": "follow-up"}[kind]
        if not ref:
            raise VolumeError(f"{label} unavailable for this {role_name}")
        derived_from = ref.get("derived_from")
        # A live run replaces the forecast; forecast-derived assets no longer match it.
        if kind == "predicted" and derived_from != "earlier" and self.live_prediction(case_id):
            raise VolumeError(f"The stored forecast {label.lower()} belongs to the precomputed forecast, "
                              "not the latest live run, so it is hidden")
        folder = self.directory(case_id).resolve()
        file = (folder / ref["file"]).resolve()
        if folder not in file.parents or not file.is_file():
            raise VolumeError(f"{label} file for the {role_name} not found")
        if file.stat().st_size > MAX_MESH_BYTES:
            raise VolumeError(f"{label} file for the {role_name} is too large")
        geometry = ref.get("geometry", default_geometry)
        if geometry == "mesh":
            info = read_ply_header(file)
        elif geometry == "points":
            info = {"points": len(read_points(file))}
        else:
            raise VolumeError(f"Unsupported geometry type '{geometry}'")
        provenance = {k: ref[k] for k in PROVENANCE_KEYS if ref.get(k) is not None}
        provenance.update(ref.get("provenance", {}))
        return file, {**info, "kind": kind, "layer": layer_id, "label": ref.get("label", label),
                      "geometry": geometry, "units": "LPS millimetres",
                      "baseline_reference": kind == "predicted" and derived_from == "earlier",
                      "provenance": provenance}

    def mesh(self, case_id: str, kind: str) -> tuple[Path, dict]:
        """Legacy route: the lung_surface layer."""
        return self.layer(case_id, kind, "lung_surface")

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
        meshes, mesh_errors, layers, layer_errors = {}, {}, {}, {}
        for kind, entries in self.layer_catalog(manifest).items():
            for layer_id in entries:
                try:
                    meta = self.layer(case_id, kind, layer_id)[1]
                    layers.setdefault(kind, {})[layer_id] = meta
                    if layer_id == "lung_surface":
                        meshes[kind] = meta
                except (VolumeError, CaseError, OSError) as error:
                    layer_errors.setdefault(kind, {})[layer_id] = str(error)
                    if layer_id == "lung_surface":
                        mesh_errors[kind] = str(error)
        return {
            **self.summary(case_id),
            "description": manifest.get("description", ""),
            "meshes": meshes,
            "mesh_errors": mesh_errors,
            "layers": layers,
            "layer_errors": layer_errors,
            "reference": available.get("earlier"),
            "volumes": available,
            "volume_errors": errors,
            "measured_metrics": manifest.get("measured_metrics"),
        }

    def prediction_ref_exists(self, case_id: str, manifest: dict) -> bool:
        return bool(self.live_prediction(case_id) or manifest["volumes"].get("predicted"))


def read_ply_header(path: Path) -> dict:
    """Validate a binary little-endian triangle PLY and return its vertex/face counts."""
    with path.open("rb") as stream:
        head = stream.read(4096)
    end = head.find(b"end_header\n")
    if not head.startswith(b"ply\n") or end < 0:
        raise VolumeError(f"{path.name} is not a PLY file")
    lines = head[:end].decode("ascii", "replace").splitlines()
    if "format binary_little_endian 1.0" not in lines:
        raise VolumeError(f"{path.name} must be binary little-endian PLY")
    counts = {}
    for line in lines:
        parts = line.split()
        if len(parts) == 3 and parts[0] == "element":
            counts[parts[1]] = int(parts[2])
    if not counts.get("vertex") or not counts.get("face"):
        raise VolumeError(f"{path.name} has no vertices or faces")
    return {"vertices": counts["vertex"], "faces": counts["face"],
            "units": "LPS millimetres"}


def read_points(path: Path) -> list[dict]:
    """Marker JSON: {"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [x, y, z], "label": "..."}]}."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VolumeError(f"{path.name} is not valid marker JSON: {error}") from error
    if not isinstance(data, dict) or data.get("coordinate_frame") != "LPS_mm":
        raise VolumeError(f"{path.name} must declare coordinate_frame LPS_mm")
    points = data.get("points")
    if not isinstance(points, list) or not 0 < len(points) <= MAX_POINTS:
        raise VolumeError(f"{path.name} must list 1-{MAX_POINTS} points")
    clean = []
    for point in points:
        xyz = point.get("xyz_mm") if isinstance(point, dict) else None
        if (not isinstance(xyz, list) or len(xyz) != 3
                or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in xyz)):
            raise VolumeError(f"{path.name} has a point without three finite xyz_mm values")
        clean.append({"xyz_mm": [float(v) for v in xyz], "label": str(point.get("label", ""))[:80]})
    return clean
