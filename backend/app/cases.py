"""Demo case store: one directory per case under <data_dir>/cases/<case_id>/.

See docs/integration-contract.md for the case.json schema.
"""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import time
import uuid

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
    "nodule_surface": ("Nodule surface", "mesh"),
    "nodule_candidates": ("AI nodule candidates", "points"),
    "nodule_markers": ("Verified nodule markers", "points"),
    "ribs_spine": ("Ribs and spine", "mesh"),
}
REVISION = re.compile(r"^[0-9]{8}T[0-9]{6}-[0-9a-f]{6}$")
FORECAST_SOURCES = ("live", "precomputed")
KEEP_RUNS = 5   # older live runs are pruned after a successful publish
PROVENANCE_KEYS = ("segmentation", "checkpoint_sha256", "forecast_revision", "derived_from", "note")


class CaseError(LookupError):
    """Unknown case or malformed case.json."""


class StaleRevision(VolumeError):
    """The client asked for a forecast revision that is no longer the selected one."""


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

    def live_run(self, case_id: str) -> dict | None:
        """The published live forecast run, or None. Raises VolumeError if the pointer is broken.

        Layout: predictions/latest.json = {"format": 2, "revision": R} pointing at
        predictions/runs/R/{forecast.npz, lung_surface.ply?, run.json}. The run folder is complete
        before the pointer is swapped, so readers never see a half-written run. A pre-P1
        predictions/latest.npz + latest.json pair is still read as revision "legacy".
        """
        folder = self.directory(case_id) / "predictions"
        pointer = folder / "latest.json"
        if not pointer.is_file():
            return None
        try:
            data = json.loads(pointer.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise VolumeError("The latest live forecast record is unreadable") from error
        if isinstance(data, dict) and data.get("format") == 2:
            revision = data.get("revision")
            if not isinstance(revision, str) or not REVISION.match(revision):
                raise VolumeError("The latest live forecast record is invalid")
            run_dir = folder / "runs" / revision
            try:
                run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise VolumeError("The latest live forecast run is missing or unreadable") from error
            return {"revision": revision, "created": run.get("created"),
                    "provenance": run.get("provenance", {}), "surface": run.get("surface", {}),
                    "volume_file": run_dir / "forecast.npz", "surface_file": run_dir / "lung_surface.ply"}
        if (folder / "latest.npz").is_file():
            return {"revision": "legacy", "created": None, "provenance": data,
                    "surface": {"status": "unavailable",
                                "reason": "this run was made before live surfaces existed"},
                    "volume_file": folder / "latest.npz", "surface_file": None}
        return None

    def forecast_source(self, case_id: str, requested: str | None = None) -> tuple[str | None, str | None]:
        """(source, revision) for the forecast to show. Default: latest live run, else precomputed."""
        if requested is not None and requested not in FORECAST_SOURCES:
            raise CaseError(f"Unknown forecast source '{requested}'")
        has_precomputed = bool(self.manifest(case_id)["volumes"].get("predicted"))
        if requested == "precomputed":
            if not has_precomputed:
                raise VolumeError("This case has no precomputed forecast")
            return "precomputed", "precomputed"
        live = self.live_run(case_id)
        if requested == "live" and not live:
            raise VolumeError("No live forecast has been run for this case yet")
        if live:
            return "live", live["revision"]
        return ("precomputed", "precomputed") if has_precomputed else (None, None)

    def _check_revision(self, case_id: str, forecast: str | None, revision: str | None) -> str | None:
        source, current = self.forecast_source(case_id, forecast)
        if revision is not None and revision != current:
            raise StaleRevision("That forecast run is no longer the one selected; reload the case")
        return source

    def prediction_ref(self, case_id: str, forecast: str | None = None) -> tuple[Volume, dict] | None:
        source, revision = self.forecast_source(case_id, forecast)
        if source == "live":
            live = self.live_run(case_id)
            return read_npz(live["volume_file"], "hu"), {**live["provenance"], "forecast_revision": revision}
        if source is None:
            return None
        ref = self.manifest(case_id)["volumes"]["predicted"]
        provenance = {"source": "precomputed", **ref.get("provenance", {})}
        return self._ref_volume(case_id, ref), provenance

    def publish_run(self, case_id: str, job: Path, provenance: dict, surface: dict) -> str:
        """Moves a finished job into predictions/runs/<revision>/ and then swaps the pointer."""
        folder = self.directory(case_id) / "predictions"
        runs = folder / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        revision = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        partial = runs / f".partial-{revision}"
        partial.mkdir()
        try:
            shutil.move(str(job / "forecast.npz"), partial / "forecast.npz")
            if surface.get("status") == "ok":
                shutil.move(str(job / "lung_surface.ply"), partial / "lung_surface.ply")
            record = {"revision": revision, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                      "provenance": provenance, "surface": surface}
            (partial / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            os.replace(partial, runs / revision)
        except Exception:
            shutil.rmtree(partial, ignore_errors=True)
            raise
        temp = folder / f".latest-{revision}.json"
        temp.write_text(json.dumps({"format": 2, "revision": revision}), encoding="utf-8")
        os.replace(temp, folder / "latest.json")   # atomic: readers see the old or the new run
        for stale in (folder / "latest.npz",):
            stale.unlink(missing_ok=True)
        finished = sorted((p for p in runs.iterdir() if REVISION.match(p.name)),
                          key=lambda p: p.stat().st_mtime_ns)
        for old in finished[:-KEEP_RUNS]:
            if old.name != revision:
                shutil.rmtree(old, ignore_errors=True)
        return revision

    def volume(self, case_id: str, kind: str, forecast: str | None = None,
               revision: str | None = None) -> tuple[Volume, dict]:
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
            self._check_revision(case_id, forecast, revision)
            found = self.prediction_ref(case_id, forecast)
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

    def generated_layers(self, case_id: str, kind: str, source: str | None = None, revision: str | None = None) -> tuple[Path, dict, dict]:
        """Resolve local generated surfaces against the immutable CT run that owns them."""
        folder = self.directory(case_id)
        provenance = {}
        if kind == "predicted" and source == "live":
            live = self.live_run(case_id)
            if revision is not None and (live is None or live["revision"] != revision):
                raise StaleRevision("That forecast run is no longer the one selected; reload the case")
            if live is None or live["revision"] == "legacy":
                return folder, {}, provenance
            folder = live["volume_file"].parent
            provenance = {"source": "live_model", "forecast_revision": live["revision"],
                          "checkpoint_sha256": live["provenance"].get("checkpoint_sha256")}
        elif kind != "earlier":
            return folder, {}, provenance
        folder = (folder / "internal-anatomy").resolve()
        try:
            entries = json.loads((folder / "layers.json").read_text(encoding="utf-8"))["layers"]
        except (FileNotFoundError, OSError, ValueError, KeyError, TypeError):
            return folder, {}, provenance
        if not isinstance(entries, dict):
            return folder, {}, provenance
        return folder, {key: entry for key, entry in entries.items()
                        if key in ("airways", "pulmonary_vessels", "nodule_surface")
                        and isinstance(entry, dict) and entry.get("file") == f"{key}.ply"}, provenance

    def layer(self, case_id: str, kind: str, layer_id: str, forecast: str | None = None,
              revision: str | None = None) -> tuple[Path, dict]:
        """One anatomy asset (binary PLY mesh or JSON points) in LPS millimetres."""
        if kind not in MESH_KINDS:
            raise CaseError(f"Unknown scan role '{kind}'")
        if layer_id not in LAYERS:
            raise CaseError(f"Unknown layer '{layer_id}'")
        label, default_geometry = LAYERS[layer_id]
        source = self._check_revision(case_id, forecast, revision) if kind == "predicted" else None
        if source == "live" and layer_id == "lung_surface":
            return self._live_surface(case_id)
        folder, generated, provenance = self.generated_layers(case_id, kind, source, revision)
        if layer_id in generated:
            ref = generated[layer_id]
            file = (folder / ref["file"]).resolve()
            if folder not in file.parents or not file.is_file() or file.stat().st_size > MAX_MESH_BYTES:
                raise VolumeError(f"{label} generated mesh missing or invalid")
            return file, {**read_ply_header(file), "kind": kind, "layer": layer_id,
                          "label": label, "geometry": "mesh", "units": "LPS millimetres",
                          "baseline_reference": False,
                          "provenance": {**provenance, "segmentation": ref["segmentation"]}}
        if kind == "earlier" and layer_id == "nodule_candidates":
            points = self.directory(case_id) / "candidate-points.local.json"
            if not points.is_file():
                raise VolumeError("No baseline candidate markers")
            return points, {"kind": kind, "layer": layer_id, "label": label, "geometry": "points",
                            "units": "LPS millimetres", "baseline_reference": False,
                            "points": len(read_points(points)), "provenance": {"source": "baseline detector"}}
        ref = self.layer_catalog(self.manifest(case_id)).get(kind, {}).get(layer_id)
        role_name = {"earlier": "baseline", "predicted": "forecast", "actual": "follow-up"}[kind]
        if not ref:
            if kind == "earlier" and layer_id == "lung_surface":
                status = self.manifest(case_id).get("baseline_surface", {})
                if status.get("status") == "unavailable":
                    raise VolumeError(f"Baseline lung surface unavailable: {status['reason']}")
            raise VolumeError(f"{label} unavailable for this {role_name}")
        derived_from = ref.get("derived_from")
        if layer_id == "nodule_surface":
            if ref.get("geometry", default_geometry) != "mesh":
                raise VolumeError("Nodule surface requires a contour mesh")
            if kind == "predicted" and (derived_from == "earlier" or not ref.get("forecast_revision")):
                raise VolumeError("No usable forecast contour")
        # A live run replaces the forecast; forecast-derived assets no longer match it.
        if source == "live" and derived_from != "earlier":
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

    def _live_surface(self, case_id: str) -> tuple[Path, dict]:
        live = self.live_run(case_id)
        surface = live["surface"]
        file = live["surface_file"]
        if surface.get("status") != "ok" or file is None or not file.is_file():
            raise VolumeError(f"Live surface unavailable: {surface.get('reason', 'not produced')}")
        if file.stat().st_size > MAX_MESH_BYTES:
            raise VolumeError("Live surface unavailable: the file is too large")
        provenance = {"source": "live_model", "forecast_revision": live["revision"],
                      "segmentation": surface.get("segmentation"),
                      "checkpoint_sha256": live["provenance"].get("checkpoint_sha256")}
        return file, {**read_ply_header(file), "kind": "predicted", "layer": "lung_surface",
                      "label": "Lung surface", "geometry": "mesh", "units": "LPS millimetres",
                      "baseline_reference": False,
                      "provenance": {k: v for k, v in provenance.items() if v is not None}}

    def mesh(self, case_id: str, kind: str) -> tuple[Path, dict]:
        """Legacy route: the lung_surface layer."""
        return self.layer(case_id, kind, "lung_surface")

    def summary(self, case_id: str) -> dict:
        manifest = self.manifest(case_id)
        return {"case_id": case_id, "label": manifest.get("label", case_id),
                "synthetic": bool(manifest.get("synthetic", False)),
                "imported": bool(manifest.get("imported", False))}

    def detail(self, case_id: str, forecast: str | None = None) -> dict:
        manifest = self.manifest(case_id)
        available, errors = {}, {}
        try:
            source, revision = self.forecast_source(case_id, forecast)
            live = self.live_run(case_id)
            forecast_error = None
        except VolumeError as error:
            source, revision, live, forecast_error = None, None, None, str(error)
        kinds = [*SCAN_KINDS, *(k for k in MASK_KINDS if k in manifest.get("masks", {}))]
        for kind in kinds:
            if kind == "actual" and "actual" not in manifest["volumes"]:
                continue
            if kind == "predicted" and source is None:
                continue
            try:
                available[kind] = self.volume(case_id, kind, forecast if kind == "predicted" else None)[1]
            except (VolumeError, OSError) as error:
                errors[kind] = str(error)
        meshes, mesh_errors, layers, layer_errors = {}, {}, {}, {}
        catalog = self.layer_catalog(manifest)
        points = self.directory(case_id) / "candidate-points.local.json"
        if points.is_file():
            catalog.setdefault("earlier", {})["nodule_candidates"] = {}
        if source == "live":
            catalog.setdefault("predicted", {}).setdefault("lung_surface", {})
        elif source is None:
            catalog.pop("predicted", None)
        for kind in ("earlier", "predicted"):
            _, generated, _ = self.generated_layers(case_id, kind, source)
            if generated:
                catalog.setdefault(kind, {}).update(generated)
        for kind, entries in catalog.items():
            for layer_id in entries:
                try:
                    meta = self.layer(case_id, kind, layer_id,
                                      forecast if kind == "predicted" else None)[1]
                    layers.setdefault(kind, {})[layer_id] = meta
                    if layer_id == "lung_surface":
                        meshes[kind] = meta
                except (VolumeError, CaseError, OSError) as error:
                    layer_errors.setdefault(kind, {})[layer_id] = str(error)
                    if layer_id == "lung_surface":
                        mesh_errors[kind] = str(error)
        baseline_surface = manifest.get("baseline_surface")
        if baseline_surface and baseline_surface["status"] == "unavailable":
            layer_errors.setdefault("earlier", {})["lung_surface"] = (
                f"Baseline lung surface unavailable: {baseline_surface['reason']}"
            )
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
            "forecast": {
                "source": source,
                "revision": revision,
                "error": forecast_error,
                "precomputed_available": bool(manifest["volumes"].get("predicted")),
                "live": None if not live else {
                    "revision": live["revision"], "created": live["created"],
                    "provenance": live["provenance"],
                    "surface": {k: v for k, v in live["surface"].items() if k != "segmentation"},
                },
            },
        }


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


FINDING_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def read_points(path: Path) -> list[dict]:
    """Marker JSON: {"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [x, y, z], "label": "...",
    "finding_id": "F1"}]}. finding_id is optional; the same id in the baseline and follow-up marker
    files links one finding across scans. Files without it stay readable."""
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
        entry = {"xyz_mm": [float(v) for v in xyz], "label": str(point.get("label", ""))[:80]}
        finding = point.get("finding_id")
        if finding is not None:
            if not isinstance(finding, str) or not FINDING_ID.match(finding):
                raise VolumeError(f"{path.name} has an invalid finding_id (letters, digits, _ . - only)")
            if any(c.get("finding_id") == finding for c in clean):
                raise VolumeError(f"{path.name} lists finding_id '{finding}' twice")
            entry["finding_id"] = finding
        clean.append(entry)
    return clean
