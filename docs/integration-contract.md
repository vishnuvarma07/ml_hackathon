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

- `earlier` is required. `actual`, `predicted`, `masks` and `measured_metrics` are optional.
- `actual` = the follow-up (T1) rigidly aligned to the earlier grid (`later` in Kai's processed NPZ).
  It is display-only and never sent to the model.
- `predicted` (optional) = a forecast Kai precomputed offline. A live run (section 4) overrides it.
- `synthetic: true` makes the UI show a SYNTHETIC banner and badge everything as non-real.
- `measured_metrics` is copied verbatim from Kai's `src.evaluate` `metrics.json` (`baseline_*` is the
  copy-earlier baseline). The app never computes metrics. No patient identifiers are stored.
- Create cases with `backend/scripts/import_case.py` (real) or `backend/scripts/make_synthetic_case.py`.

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
5. The API stores the result as `cases/<id>/predictions/latest.npz` + `latest.json` (provenance).

Only one prediction runs at a time. The model is **available** only if the checkpoint file exists,
`src/model.py` exists and the configured Python can import torch, scipy, SimpleITK and pydicom.
Otherwise every prediction request returns `503 model_unavailable`.

To swap in a different model (another CLI, an in-process torch call, a crop-only model), change only
`model_adapter.py` and keep the `Prediction(volume, provenance)` return value.

## 5. HTTP API

All errors: `{"error": {"code": "...", "message": "..."}}`.

| Method & route | Response |
|---|---|
| `GET /api/health` | `{status, disclaimer, cases, model: {available, reason \| checkpoint, device, busy}}` |
| `GET /api/model` | model status object (as above) |
| `GET /api/cases` | `{cases: [{case_id, label, synthetic}]}` |
| `GET /api/cases/{id}` | `{case_id, label, synthetic, description, reference, volumes: {kind: meta}, volume_errors, measured_metrics}` |
| `GET /api/cases/{id}/volumes/{kind}` | raw bytes, little-endian, C-order Z/Y/X; `int16` HU or `uint8` mask. Metadata in the `X-Volume-Meta` JSON header |
| `POST /api/cases/{id}/predict` | `200 {status: "complete", volume: meta}` · `503 model_unavailable` · `500 prediction_failed` · `404 not_found` |
| `GET /api/metrics` | imported cohort metrics, or `{available: false}` |
| `GET /api/results` | `{reported, imported}`: `reported` = held-out table quoted from `reports/pilot-results.md` (via `backend/app/reported_results.json`, with `verified_against_report`); `imported` = `demo_data/metrics/cohort.json` or `null` |

`kind` ∈ `earlier`, `predicted`, `actual`, `baseline` (copy-earlier, computed as earlier clipped to
[-1000, 400]; labeled "not a prediction"), `lung`, `covered`.

Volume meta: `{shape_zyx, spacing_xyz_mm, origin_xyz_mm, offset_zyx, dtype, unit, provenance}`.
`provenance.source` ∈ `live_model`, `precomputed`, `synthetic_fixture`, `copy_baseline`. The UI labels
each source differently and never shows synthetic or baseline output as a real prediction.

A real 165×151×151 case is about 7.5 MB per volume as int16 (gzip-compressed in transit).

## 6. Results shown in the app

The app computes no metrics. It shows two things, both produced by Kai:

1. **Held-out table** (always shown): the 150-patient-expansion table in `reports/pilot-results.md`,
   transcribed into `backend/app/reported_results.json`. `backend/tests/test_api.py` fails if any number
   there is missing from the report, and the UI shows a warning if the check fails at runtime. When Kai
   updates the report, update that JSON in the same commit.
2. **Per-case and imported cohort metrics**: copied by `import_case.py` from `src.evaluate`'s
   `metrics.json` (`patients[]` rows with `patient_id`, `baseline_*`/`model_*` keys, and a `metrics`
   macro block).

The "Change vs earlier" overlay tints |scan − earlier| (both clipped to [-1000, 400] HU, from 100 HU) and
is labeled as a visual aid. It is not a metric.
