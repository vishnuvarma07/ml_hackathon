# LungTwin product layer: handoff (December 3, 2026)

> **Kai: start with [STATUS-FOR-KAI.md](STATUS-FOR-KAI.md)** — what's done and your checklist.

For Codex (continue implementation; do not restart) and Kai. Demo: **December 7**. Research prototype,
not a clinical tool.

Ownership: Kai owns `src/`, `tests/`, `configs/`, `reports/`, `data/`, `models/`. The product layer is
`backend/`, `frontend/` and `docs/`. **Do not edit Kai's files.** The only shared file touched is
`.gitignore` (product paths appended to the allowlist).

## What works (verified)

- **Backend (FastAPI)** loads cases from `demo_data/cases/<id>/case.json`, validates geometry, serves
  volumes as int16 HU or uint8 masks, and places 3D crops on the earlier grid. It also serves the
  copy-earlier baseline and the measured metrics, and serves the built frontend from `/`.
- **Model adapter** (`backend/app/model_adapter.py`) wraps Kai's `python -m src.model ... --checkpoint`
  CLI in fresh job dirs, one run at a time. With no checkpoint or env it returns
  `503 Model unavailable: <reason>`. A failed run returns `500 prediction_failed` and partial output is
  discarded.
- **Viewer (React + Vite, canvas)** shows three columns (Earlier CT · Predicted follow-up · Actual
  follow-up) in axial, coronal and sagittal views, or one plane enlarged. It has a synchronized
  crosshair (click/drag), per-axis slice sliders, Option/Alt + wheel for slices, Lung / Mediastinum / Bone
  window presets, a HU probe under each column, an optional lung-mask outline, and purple hatching
  outside a crop. The middle column can switch to the **copy-earlier baseline**, labeled "not a
  prediction".
- **Labeling safeguards:** a SYNTHETIC banner on synthetic cases. The prediction badge shows its
  provenance: live model / precomputed / SYNTHETIC TEST FIXTURE. Synthetic metrics are flagged as test
  values. The results panel only shows metrics imported from Kai's `metrics.json`, model vs. copy
  baseline, for the case and the held-out cohort, with source and checkpoint.
- **Vertical slice on synthetic data**: backend → frontend → viewer, tested in the browser.
- **Held-out results panel** (added Dec 3, second pass): always shows Kai's 150-patient-expansion table
  (copy T0 vs 84- and 150-patient checkpoints, 12 patients) quoted from `reports/pilot-results.md`, with
  a test that pins every number to that report. Imported `metrics.json` values are listed beneath it.
- **Follow-up field of view**: `actual` is brown-hatched where `covered` = 0 (the synthetic phantom now
  has a `covered` mask with the top 10 slices missing, to exercise this).
- **Change vs earlier overlay** (toggle): orange = brighter than earlier, blue = darker; labeled as a
  visual aid, not a metric. Applies to the prediction/baseline and actual columns.
- **Keyboard**: ↑/↓ step one slice, PgUp/PgDn five, along the last plane clicked. Loading spinners.

- **December 4 (Kai's UI brief):** timeline, 3D + slices mode with linked lung surfaces and a cut plane,
  signed-change and forecast-error overlays with scales, the five-endpoint results table, and
  `import_demo_package.py` for `src.package_demo` output. See STATUS-FOR-KAI.md.

## What does not work yet / untested

1. **The live model path has not run against Kai's real `src.model` + checkpoint.** It is tested only
   with a fake model script (no torch on this Mac). First thing to verify on Kai's PC (Codex task 1).
2. **No real cases imported yet.** They need Kai's processed NPZs (Kai item 2).
4. No frontend unit tests; the frontend was checked manually in the browser.
5. Volumes are gzip-compressed on each request. That's fine for a few cases.

## Setup and run

### macOS / Linux (development)

```bash
cd backend && python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/make_synthetic_case.py          # writes demo_data/cases/synthetic-phantom
.venv/bin/python -m pytest -q                            # 8 tests
.venv/bin/uvicorn app.main:app --port 8000               # API
cd ../frontend && npm install && npm run dev             # http://localhost:5173 (proxies /api → :8000)
```

### Windows demo machine (Kai's PC; real data stays there)

```powershell
Set-Location D:\LungTwin
git switch main; git pull
.\.venv\Scripts\python.exe -m pip install fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1 pytest==8.3.5
Set-Location frontend; npm install; npm run build; Set-Location ..    # needs Node 18+; or copy frontend/dist from a dev machine
$env:LUNGTWIN_CHECKPOINT = "D:\LungTwin\models\cohort150.pt"
$env:LUNGTWIN_PYTHON = "D:\LungTwin\.venv\Scripts\python.exe"
$env:LUNGTWIN_DEVICE = "cuda"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
# open http://localhost:8000  (single process: API + built frontend)
```

Environment variables: `LUNGTWIN_DATA_DIR` (default `<repo>/demo_data`), `LUNGTWIN_CHECKPOINT`,
`LUNGTWIN_PYTHON` (default: the backend's Python), `LUNGTWIN_DEVICE` (default `cpu`),
`LUNGTWIN_ML_ROOT` (default repo root), `LUNGTWIN_MODEL_TIMEOUT` (default 600 s).

### Import a real held-out case (Kai's machine)

```powershell
.\.venv\Scripts\python.exe -m src.model <processed>.npz D:\tmp\forecast.npz --checkpoint models\cohort150.pt --device cuda
.\.venv\Scripts\python.exe backend\scripts\import_case.py --processed data\processed\<series>.npz `
  --case-id heldout-01 --label "Held-out case 1" --forecast D:\tmp\forecast.npz --checkpoint models\cohort150.pt `
  --metrics reports\cohort150\metrics.json --patient-id <NLST id>
```

`src.model` reads only `hu` and geometry from the processed NPZ, so passing the processed file is fine.
The patient ID is used only to find the metrics row; it is not written to the case.

## API and model contract

See [integration-contract.md](integration-contract.md): case manifest, NPZ format, crop rules, model
artifact, adapter steps, and every route. Summary:
`GET /api/health` · `GET /api/model` · `GET /api/cases` · `GET /api/cases/{id}` ·
`GET /api/cases/{id}/volumes/{earlier|predicted|actual|baseline|lung|covered}` ·
`POST /api/cases/{id}/predict` · `GET /api/metrics`.

## Tests and checks performed

- `backend/tests/test_api.py` (6 passing): case listing and volume bytes; copy-baseline clipping;
  `503 model_unavailable` without a checkpoint; a live prediction through a fake CLI that returns a
  **crop**, placed at offset [2,3,4]; a model failure giving `500` with no partial output served;
  404s for unknown or path-traversal case IDs and unknown kinds; misaligned crops rejected.
- `npm run build` (TypeScript strict) passes.
- In the browser with the synthetic phantom: all nine panels render; the crop fixture shows in the
  right place with hatching; crosshair sync works across columns and planes; Run model shows "Model
  unavailable: No checkpoint configured"; the copy-baseline toggle and lung-mask outline work.
- The importer was tested on a synthetic stand-in for a processed NPZ with fake metrics: the metrics
  table rendered and the synthetic warnings showed. That test case was then deleted.
- Single-process mode (`uvicorn` serving `frontend/dist` and `/api`) checked with curl.

See [DEMO.md](DEMO.md) for the five-minute demo script.

## Files

```
backend/app/config.py          env settings
backend/app/volumes.py         NPZ loading, geometry validation, crop offset, int16 encoding
backend/app/cases.py           case store (case.json), volume kinds, live vs precomputed prediction
backend/app/model_adapter.py   ONLY model-specific code (Kai's CLI wrapper)
backend/app/reported_results.json  Kai's held-out table, quoted from reports/pilot-results.md
backend/app/main.py            FastAPI routes, error format, static frontend
backend/scripts/make_synthetic_case.py   synthetic phantom + labeled crop fixture
backend/scripts/import_case.py           import Kai's processed case, forecast, metrics
backend/tests/test_api.py
frontend/src/api.ts            typed API client, binary volume loader
frontend/src/geometry.ts       plane ↔ voxel mapping, orientation, window presets
frontend/src/SlicePanel.tsx    one canvas plane (crop-aware, crosshair, mask outline)
frontend/src/Viewer.tsx        comparison grid, toolbar, provenance badges
frontend/src/App.tsx           case selection, Run model, banners, measured-metrics panel
docs/integration-contract.md   the contract
demo_data/                     (git-ignored) cases, jobs, imported metrics
```

**Branch:** all product work, including P0 and P1 (December 4), is merged into `main`. There are no other
branches; pull `main`.

## Prioritized tasks for Codex

1. **On Kai's PC: run the real model through the app.** Set the env vars above, then
   `GET /api/model` should report `available: true`. Run model on an imported case, then check the
   badge, the timing and that the forecast lines up with the earlier scan in all three planes. Fix
   anything in `model_adapter.py` only.
2. **Import 2–3 real held-out cases** with `import_case.py` (from Kai's cohort150 test split). Check the
   orientation against Kai's QC PNGs: anterior up in axial, superior up in coronal and sagittal, and
   patient left on screen right.
3. ~~Draw the `covered` mask~~ (done).
4. ~~3D view~~ (done December 4: `Surfaces3D.tsx`, `/api/cases/{id}/meshes/{kind}`).
5. Demo polish: ~~change overlay, keyboard stepping, spinners~~ (done); preloading the next case.
6. Add a frontend smoke test (Playwright: load the synthetic case, assert the SYNTHETIC banner and the
   "Model unavailable" message).
7. Docs cleanup; add a short README section that links here (coordinate with Kai, since README is his).

Rules to keep: never present synthetic or baseline output as a prediction; show only metrics Kai
measured; no accounts and no uploads; keep CT, volumes and weights out of Git.

## Needed from Kai

1. **Demo checkpoint**: which file (`models/cohort150.pt`?) and its SHA-256.
2. **Demo cases**: 2–3 held-out patients to show (cohort150 test split, ideally with visible change),
   and the paths of their processed NPZs. Run `import_case.py` with them on your PC.
3. **Metrics file**: confirm `reports/cohort150/metrics.json` (with `--exclude-manifest`, 12 patients)
   is the one to show, and that it includes model and baseline numbers.
4. **Demo machine**: confirm the demo runs on your PC (data stays local), and that Node 18+ can be
   installed there or a prebuilt `frontend/dist` copied over.
5. **Model output**: will any planned model emit a crop instead of the full grid? The app supports
   it if the crop's origin lies on the earlier grid.
6. Is it OK to show the Zenodo nodule point annotations as markers in the viewer? This is display only;
   they never enter the model.
