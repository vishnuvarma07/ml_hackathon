# LungTwin app ↔ model integration contract (v1)

This defines how the demo app (backend/ + frontend/) loads cases and calls Kai's model. It builds on
Kai's CLI contract in [reports/contract.md](../reports/contract.md) and does not change it. Research
prototype. Not for clinical use.

## 1. Coordinate system and volume file format

- **Reference grid** = the earlier (T0) scan after `src.preprocess`: 2 mm isotropic, LPS orientation,
  arrays in **Z/Y/X** order (z → superior, y → posterior, x → patient left).
- Each volume is an **NPZ** with:

| Array | Type | Meaning |
|---|---|---|
| `<key>` (usually `hu`) | float32 Z/Y/X, or bool for masks | HU values (or mask) |
| `spacing_xyz` | float64 (3,) | mm per voxel, X/Y/Z |
| `origin_xyz` | float64 (3,) | physical position of voxel (0,0,0), mm, X/Y/Z |
| `direction_xyz` | float64 (3,3) | direction cosines (identity for LPS) |

- **Crops are supported.** A predicted (or any) volume may be an axis-aligned 3D crop of the reference
  grid: same spacing and direction, and an origin that lands exactly on a reference voxel. The backend
  computes `offset_zyx` = where the crop starts on the reference grid and rejects volumes that are not
  aligned ("origin is not on a voxel of the reference grid"). The viewer draws areas outside a crop as
  purple hatching, never as air.
- Limits: at most 30 M voxels; values must be finite.
- The `covered` mask (1 = inside the follow-up's field of view) is drawn on the **Actual** column:
  voxels where it is 0 are brown-hatched, so missing data never looks like air.

## 2. Case directory and manifest

One directory per case: `demo_data/cases/<case_id>/` (`case_id`: letters, digits, `-`, `_`). All of
`demo_data/` is git-ignored. `case.json`:

```json
{
  "contract_version": 1,
  "label": "Held-out case 1",
  "synthetic": false,
  "description": "NLST held-out case ...",
  "volumes": {
    "earlier":   {"file": "case.npz", "key": "hu"},
    "actual":    {"file": "case.npz", "key": "later"},
    "predicted": {"file": "forecast.npz", "key": "hu",
                  "provenance": {"checkpoint": "cohort150.pt", "checkpoint_sha256": "..."}}
  },
  "masks": {"lung": {"file": "case.npz", "key": "lung"}, "covered": {"file": "case.npz", "key": "covered"}},
  "measured_metrics": {
    "source": "reports/cohort150/metrics.json", "checkpoint": "cohort150.pt",
    "case":   {"baseline_lung_mae_hu": 0, "model_lung_mae_hu": 0, "baseline_overlap_mae_hu": 0, "model_overlap_mae_hu": 0},
    "cohort": {"patients": 12, "baseline_lung_mae_hu": 0, "model_lung_mae_hu": 0, "baseline_overlap_mae_hu": 0, "model_overlap_mae_hu": 0}
  }
}
```

- `earlier` is required. `actual`, `predicted`, `masks`, `meshes` and `measured_metrics` are optional.
- `meshes` (optional): `{"earlier"|"predicted"|"actual": {"file": "<name>.ply"}}` — lung surfaces written by
  Kai's `src.mesh.write_mesh`: **binary little-endian PLY, float x/y/z vertices in LPS millimetres**,
  triangle faces (`list uchar int`). Same physical frame as the CT grid, so the 3D cut plane lines up with
  the CT slice. If a live run replaces the precomputed forecast, the stored `predicted` surface is hidden
  (it no longer matches).
- `actual` = the follow-up (T1) rigidly aligned to the earlier grid (`later` in Kai's processed NPZ).
  It is display-only and never sent to the model.
- `predicted` (optional) = a forecast Kai precomputed offline. A live run (section 4) overrides it.
- `synthetic: true` makes the UI show a SYNTHETIC banner and badge everything as non-real.
- `measured_metrics` is copied verbatim from Kai's `src.evaluate` `metrics.json` (`baseline_*` is the
  copy-earlier baseline). The app never computes metrics. No patient identifiers are stored.
- Create cases with:
  - `backend/scripts/import_demo_package.py` — **preferred**: imports one folder written by Kai's
    `python -m src.package_demo --output <dir>` (`earlier/forecast/actual.npz`, `coverage.npz` with
    `covered` + `lung`, `earlier/forecast/actual.ply`, `metrics.json` with `copy_lung_mae_hu`,
    `forecast_lung_mae_hu`, `checkpoint_sha256`).
  - `backend/scripts/import_case.py` — a `src.preprocess` NPZ plus an optional forecast and `metrics.json`.
  - `backend/scripts/make_synthetic_case.py` — the labeled synthetic phantom (with lung surfaces for the
    earlier and actual scans, none for its test-fixture "forecast").

## 3. Model artifact and required preprocessing

| Item | Value |
|---|---|
| Model code | `src/model.py` in this repo (`ResidualUNet`, `python -m src.model`) |
| Checkpoint | a trusted `.pt` state dict (e.g. `models/cohort150.pt`), outside Git. Path given by `LUNGTWIN_CHECKPOINT` |
| Python env | Kai's `.venv` with torch, scipy, SimpleITK, pydicom. Path given by `LUNGTWIN_PYTHON` |
| Device | `LUNGTWIN_DEVICE` = `cuda` (3060 Ti) or `cpu` |
| Input preprocessing | earlier DICOM → `python -m src.preprocess --dicom <series> --output input.npz` (2 mm LPS, HU). For demo cases this was already done by `src.preprocess`; the backend reuses `earlier` |
| Output | NPZ, same keys; `hu` = forecast in HU clipped to [-1000, 400]; full grid **or** an aligned crop |

## 4. Backend ↔ model call (the adapter)

All model-specific code lives in [backend/app/model_adapter.py](../backend/app/model_adapter.py).
`ModelAdapter.predict(earlier)`:

1. Creates a fresh job dir `demo_data/jobs/job-<time>-<id>/`.
2. Writes `input.npz` from the case's `earlier` volume (hu float32 + geometry).
3. Runs `<LUNGTWIN_PYTHON> -m src.model input.npz forecast.npz --checkpoint <ckpt> --device <dev>`
   with cwd = `LUNGTWIN_ML_ROOT` (default: repo root), timeout `LUNGTWIN_MODEL_TIMEOUT` (default 600 s).
4. On exit 0, validates `forecast.npz` (finite, geometry, on the reference grid). Otherwise it deletes
   partial output, keeps stdout/stderr in `model.log` and returns a generic error.
5. If the forecast covers the whole earlier grid, runs `<LUNGTWIN_PYTHON> -m src.mesh forecast.npz
   lung_surface.ply` (Kai's `lung_mask` + marching cubes, same cwd and timeout) and validates the PLY.
   A crop gets no surface ("covers only part of the scan"). A surface failure never fails the forecast.
6. The API publishes the run as `cases/<id>/predictions/runs/<revision>/` and swaps the
   `predictions/latest.json` pointer atomically (section 9).

Only one prediction runs at a time. The model is **available** only if the checkpoint file exists,
`src/model.py` exists and the configured Python can import torch, scipy, SimpleITK and pydicom.
Otherwise every prediction request returns `503 model_unavailable`.

To swap in a different model (another CLI, an in-process torch call, a crop-only model), change only
`model_adapter.py` and keep the `Prediction(volume, provenance, job, surface)` return value.

## 5. HTTP API

All errors: `{"error": {"code": "...", "message": "..."}}`.

| Method & route | Response |
|---|---|
| `GET /api/health` | `{status, disclaimer, cases, model: {available, reason \| checkpoint, device, busy}}` |
| `GET /api/model` | model status object (as above) |
| `GET /api/cases` | `{cases: [{case_id, label, synthetic}]}` |
| `GET /api/cases/{id}` | `{case_id, label, synthetic, description, reference, volumes: {kind: meta}, volume_errors, meshes: {kind: meta}, mesh_errors, layers: {role: {layer: meta}}, layer_errors: {role: {layer: message}}, measured_metrics, forecast}`. `?forecast=live\|precomputed` picks the forecast (default: latest live run, else precomputed). `forecast` = `{source, revision, error, precomputed_available, live: {revision, created, provenance, surface} \| null}` |
| `GET /api/cases/{id}/meshes/{role}/{layer}` | one anatomy layer: PLY bytes, or JSON `{…meta, points}` for markers; `X-Mesh-Meta` header. `422` with "<Layer> unavailable for this <baseline\|forecast\|follow-up>" if absent or stale; `404` for unknown roles/layers. For `predicted`, accepts `?forecast=&revision=`; `409 stale_revision` if that revision is no longer the selected one |
| `GET /api/cases/{id}/meshes/{earlier\|predicted\|actual}` | the PLY file; `X-Mesh-Meta` header `{vertices, faces, units, kind}`. `422` if missing or stale, `404` for unknown kinds |
| `GET /api/cases/{id}/volumes/{kind}` | raw bytes, little-endian, C-order Z/Y/X; `int16` HU or `uint8` mask. Metadata in the `X-Volume-Meta` JSON header. `predicted` accepts `?forecast=&revision=` like layers (`409` if stale) |
| `POST /api/cases/{id}/predict` | `200 {status: "complete", revision, volume: meta, surface: {status: "ok"\|"unavailable", reason?, vertices?, faces?, seconds?}}` · `503 model_unavailable` · `500 prediction_failed` · `404 not_found` |
| `GET /api/metrics` | imported cohort metrics, or `{available: false}` |
| `GET /api/results` | `{reported, imported}`: `reported` = held-out endpoint table quoted from `docs/ML-EXPERIMENT-STATUS.md` (via `backend/app/reported_results.json`, with `verified_against_report`); `imported` = `demo_data/metrics/cohort.json` or `null` |

`kind` ∈ `earlier`, `predicted`, `actual`, `baseline` (copy-earlier, computed as earlier clipped to
[-1000, 400]; labeled "not a prediction"), `lung`, `covered`.

Volume meta: `{shape_zyx, spacing_xyz_mm, origin_xyz_mm, offset_zyx, dtype, unit, provenance}`.
`provenance.source` ∈ `live_model`, `precomputed`, `synthetic_fixture`, `copy_baseline`. The UI labels
each source differently and never shows synthetic or baseline output as a real prediction.

A real 165×151×151 case is about 7.5 MB per volume as int16 (gzip-compressed in transit).

## 6. Results shown in the app

The app computes no metrics. It shows two things, both produced by Kai:

1. **Held-out endpoint table** (always shown, with test counts): whole-lung error, lung surface, existing
   nodule regions, nodule growth and new-lesion visibility from `docs/ML-EXPERIMENT-STATUS.md`,
   transcribed into `backend/app/reported_results.json`. The first row is also shown as a headline above
   the viewer. `backend/tests/test_api.py` fails if any number
   there is missing from the report, and the UI shows a warning if the check fails at runtime. When Kai
   updates the report, update that JSON in the same commit.
2. **Per-case and imported cohort metrics**: copied by `import_case.py` from `src.evaluate`'s
   `metrics.json` (`patients[]` rows with `patient_id`, `baseline_*`/`model_*` keys, and a `metrics`
   macro block).

Overlays (visual aids, never metrics; both scans clipped to [-1000, 400] HU):
- **Change vs earlier**: signed (scan − earlier), blue darker / orange brighter, from ±100 to ±500 HU.
- **Forecast error**: |forecast − actual| (or copy-forward − actual), 50 to 400 HU, drawn only where
  `covered` = 1, on the forecast column. Needs an actual follow-up.

## 7. Time horizons

The timeline offers Baseline and 12 mo (the annual checkpoint). 3 and 6 months are shown disabled until a
model output **and** an evaluation exist for those horizons. To add one, Kai provides a checkpoint/CLI per
horizon and its held-out results; the adapter and `case.json` would gain a `horizon` field.

## 8. Anatomy layers (P0, December 4)

Optional `case.json` key, indexed by scan role and an **allowlisted** layer id:

```json
"layers": {
  "earlier":   {"airways": {"file": "layers/earlier_airways.ply", "segmentation": "automatic airway mask (method)"},
                "nodule_markers": {"file": "layers/earlier_nodule_markers.json", "segmentation": "reviewed annotation (source)"}},
  "predicted": {"airways": {"file": "layers/predicted_airways.ply", "segmentation": "...", "forecast_revision": "<sha256 or run id>"},
                "pulmonary_vessels": {"file": "layers/predicted_pulmonary_vessels.ply", "segmentation": "...", "derived_from": "earlier"}},
  "actual":    {"pulmonary_vessels": {"file": "layers/actual_pulmonary_vessels.ply", "segmentation": "..."}}
}
```

| Layer id | Geometry | Notes |
|---|---|---|
| `lung_surface` | PLY mesh | Legacy `meshes` entries appear as this layer; no repackaging needed |
| `airways` | PLY mesh | |
| `pulmonary_vessels` | PLY mesh | Separate artery/vein ids only when Kai supplies reviewed separate labels |
| `nodule_surface` | PLY mesh | LPS contour-derived mesh. Predicted role requires forecast revision and a contour from that forecast. |
| `nodule_markers` | JSON points | `{"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [x, y, z], "label": "...", "finding_id": "F1"}]}`, 1–500 points, drawn as 3 mm spheres, display only. `finding_id` is optional (letters, digits, `_ . -`, unique per file); the same id in the `earlier` and `actual` files links one finding (section 10) |
| `ribs_spine` | PLY mesh | Optional slot |

Rules:
- All geometry in patient-space **LPS millimetres**, same frame as the CT grid. The viewer never centres or
  normalises a mesh; every layer shares the camera and the CT cut plane.
- Unknown layer ids are ignored. Files must resolve inside the case directory. PLY must be binary
  little-endian; marker JSON must declare `LPS_mm`.
- `predicted` layers need `forecast_revision`, unless `derived_from: "earlier"`. Then the layer is a
  **baseline reference**, labeled as such, and survives a live run. Forecast-derived layers are hidden after a
  live run because they belong to the precomputed forecast.
- The forecast panel shows no anatomy if the case has no forecast volume.
- Import: put a `layers.json` in the `src.package_demo` folder (format in `import_demo_package.py --help`).
  `segmentation` is required for every entry. Existing packages without it import unchanged.

## 9. Live forecast runs (P1, December 4)

```
cases/<id>/predictions/
  latest.json                    {"format": 2, "revision": "20261204T175537-4c5bb8"}
  runs/<revision>/forecast.npz   the model output (full grid or crop)
  runs/<revision>/lung_surface.ply   only if the surface step succeeded
  runs/<revision>/run.json       {revision, created, provenance, surface: {status, reason?, ...}}
```

- The run folder is written as `runs/.partial-<revision>/`, renamed when complete, and only then is
  `latest.json` replaced (temp file + `os.replace`). Readers see the old run or the new one, never a mix.
- Inference failure publishes nothing: the previous run stays current. Surface failure publishes the
  CT with `surface.status = "unavailable"` and the UI says **Live surface unavailable: <reason>**.
- The live surface is served as `predicted/lung_surface` with `provenance.forecast_revision` equal to
  the run's revision. Other forecast-derived layers in `case.json` belong to the precomputed forecast
  and stay hidden while a live run is shown; `derived_from: "earlier"` references stay visible.
- `?forecast=precomputed` shows the packaged forecast and its layers regardless of live runs, so the
  benchmark comparison is always available. Case scores describe only the packaged forecast.
- The newest 5 runs are kept. The pre-P1 `predictions/latest.npz` + `latest.json` pair is still read
  (revision `legacy`, no surface).

## 10. Nodule finding navigation (December 6)

Implements section 1 of [NODULE-VIEWER-HANDOFF.md](NODULE-VIEWER-HANDOFF.md).

- **Findings** come from the `earlier` and `actual` `nodule_markers` layers. Markers with the same
  `finding_id` are one linked finding; markers without one are single-scan findings and are never
  paired by position. The follow-up marker must already be registered into the baseline grid and is
  labeled "observed". Forecast markers are not used, and no marker is ever sent with a forecast request
  (the model input is the earlier CT and its geometry only; tested).
- **Jump to baseline nodule / Jump to actual nodule** move the shared cursor, so every panel shows the
  same physical slice (**Shared location**; there is no per-panel centring mode).
- **Voxel index:** `inverse(direction) · (p − origin) ÷ spacing` (X/Y/Z), rounded once, then reordered
  to the viewer's Z/Y/X. Out-of-grid points are never snapped. The follow-up jump also requires the
  `covered` mask at that voxel when the case has one. A missing, out-of-grid or uncovered marker
  disables its button and the tooltip gives the reason.
- **Signed off-plane distance** is measured along the physical normal of the active plane (the direction
  column of its voxel axis) from the current slice point. With identity direction: axial `+` = superior
  (+Z), coronal `+` = posterior (+Y), sagittal `+` = patient left (+X). Within half a voxel = on the
  slice (solid ring); otherwise a dashed projected ring, with the distance for the selected finding.
- **Direction:** volume metadata now includes `direction_xyz` (columns = voxel-axis directions). The math
  supports any orthonormal direction (flipped and oblique fixtures are tested), but this release enables
  jumps, distances and slice markers **only for the identity matrix**; otherwise the bar says they are off.
- Tests: `frontend/tests/findings.test.mjs` (`npm test` in `frontend/`) holds the handoff's synthetic
  acceptance case: baseline → XYZ [10, 10, 10], actual → [12, 15, 12], coronal +9.1 mm then −0.9 mm,
  plane switches keep the cursor, missing / outside-grid / outside-coverage cases.


The forecast anatomy source switch changes only airways and pulmonary vessels. Baseline anatomy reference reuses the earlier-role meshes and retains its source label alongside live or packaged CT. The forecast lung shell and any qualified nodule surface keep their own source.

### Local baseline import

The comparison preview accepts a prepared baseline-only NPZ at POST /api/cases/import. Send the file as application/octet-stream with an optional percent-encoded display name in X-Case-Label. The predictable inputs are hu, spacing_xyz, origin_xyz, and direction_xyz, with a 2 mm isotropic LPS grid. The endpoint accepts up to 128 MiB, 30 million voxels, and 512 voxels per axis. An accepted import publishes only the earlier CT under a generated case ID.

For a folder with one classic CT series, first run the existing preprocessor from the ML checkout:

    .\.venv\Scripts\python.exe -m src.preprocess --dicom "<single-series-folder>" --output "<private-folder>\baseline.npz"

Then use Import scan. If the source contains multiple series, prepare the intended series in its own directory before running the preprocessor. Browser DICOM folder selection is not available in this revision.

### Same-case nodule surface

In 3D + slices, open Layers and Add a nodule contour. The local contour NPZ contains a nonempty boolean mask (ZYX), spacing_xyz, origin_xyz, direction_xyz, and scalar ct_sha256. ct_sha256 is the SHA-256 of the exact CT NPZ stored by the case, either earlier.npz or the current run's forecast.npz. Derive the mask from that scan and retain its source documentation. A matching file hash proves linkage, not clinical accuracy. An imported contour is labeled user-supplied. Baseline contours stay in the baseline panel and forecast contours stay with their exact forecast revision. The existing marker tools remain available for point-only cases.
