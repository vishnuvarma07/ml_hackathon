# LungTwin demo: status and Kai's checklist (December 3, 2026)

Demo day: **December 7**. Everything below is on `main`. Research prototype, not a clinical tool.

**TL;DR:** The app works end to end on synthetic data. It already shows your 150-patient held-out
results. Three things only you can do will turn it into the real demo: run it once with the real
checkpoint, import 2–3 held-out cases, and confirm which numbers we present. The full checklist with
commands is in [section 3](#3-kais-checklist-in-order).

## 1. What we built (product layer: `backend/`, `frontend/`, `docs/`)

None of your files were changed (`src/`, `tests/`, `configs/`, `reports/`, `data/`, `models/`). The
only shared file touched is `.gitignore`, where product paths were added to the allowlist.

| Area | What it does |
|---|---|
| **FastAPI backend** | Lists cases, serves case metadata and volumes (int16 HU / uint8 masks), the copy-earlier baseline, your results, and the built frontend. One process on port 8000. |
| **Model adapter** (`backend/app/model_adapter.py`) | The **only** model-specific code. It wraps your CLI `python -m src.model input.npz forecast.npz --checkpoint … --device …` in a fresh job folder and validates the output geometry. With no checkpoint it returns `503 Model unavailable: <reason>`. If the run fails it returns `500 prediction_failed` and discards partial output. |
| **Viewer** (React + Vite, canvas) | Earlier CT → Predicted follow-up → Actual follow-up, in axial, coronal and sagittal views, on one synchronized crosshair. Window presets, HU probe, lung-mask outline, copy-baseline toggle, a "change vs earlier" overlay labeled as a visual aid, and keyboard slice stepping. 3D crops are supported, and areas outside a crop are hatched. Areas outside the follow-up's field of view (`covered` = 0) are hatched too, so missing data never looks like air. |
| **Results panel** | Always shows your 150-patient-expansion table (copy T0 vs 84- and 150-patient checkpoints, 12 held-out patients), quoted from `reports/pilot-results.md`. A test fails if any number shown isn't in your report. Per-case metrics appear only after `import_case.py` copies them from your `metrics.json`. **The app computes no metrics.** |
| **Safeguards** | Synthetic cases get a SYNTHETIC banner and warning badges. Every prediction badge states where it came from: live model, precomputed, synthetic fixture or copy baseline. The baseline is labeled "not a prediction". There are no uploads and no accounts. CT data, volumes and weights are git-ignored, and their locations are set by environment variables. |
| **Docs** | [integration-contract.md](integration-contract.md) is the interface. [HANDOFF.md](HANDOFF.md) covers setup and details. [DEMO.md](DEMO.md) is the five-minute script. |

### Verified (on the Mac, synthetic data only)

- **Backend tests:** 7 pass, run from `backend/`. They cover case and volume serving, baseline
  clipping, 503 with no checkpoint, a live prediction through a **fake** model CLI that returns a crop,
  model failure leaving no partial output, 404s and path traversal, misaligned crops being rejected,
  and the results numbers matching your report.
- **Frontend build:** `npm run build` passes with strict TypeScript.
- **In the browser:**
  - All nine panels render and the crosshair stays in sync.
  - "Run model" shows "Model unavailable".
  - The overlay, field-of-view hatching and keyboard stepping work.
  - With the backend stopped, the page shows a clear red error message.
- **Single-process mode** (`uvicorn` serving the API and `frontend/dist`) works.

### Not verified yet

- **Your real `src.model` with a real checkpoint has never run through the app.** There's no torch on
  the Mac.
- No real case has been loaded, so orientation on real anatomy hasn't been checked.
- There's no 3D surface view (optional) and no automated browser test.

## 2. The interface you need to match

Full spec: [integration-contract.md](integration-contract.md). In short:

| Item | Required |
|---|---|
| **Model call** | `<LUNGTWIN_PYTHON> -m src.model input.npz forecast.npz --checkpoint <ckpt> --device <cuda\|cpu>`, run with cwd = repo root. Exit 0 on success. Timeout 600 s (`LUNGTWIN_MODEL_TIMEOUT`). |
| **Input NPZ** (written by the app) | `hu` float32 Z/Y/X (the earlier scan), `spacing_xyz`, `origin_xyz`, `direction_xyz`. This is the same grid `src.preprocess` produces: 2 mm, LPS. |
| **Output NPZ** | `hu` = forecast in HU clipped to [-1000, 400], with the same geometry keys. Either the full earlier grid **or** an axis-aligned crop with the same spacing and direction, whose origin falls exactly on an earlier-grid voxel. Values must be finite, at most 30 M voxels. |
| **Processed case NPZ** (for `import_case.py`) | `hu`, `later` (T1 aligned to the T0 grid), `lung`, `covered`, `spacing_xyz`, `origin_xyz`, `direction_xyz`. |
| **Metrics JSON** (from `src.evaluate`) | `patients[]` rows with `patient_id` and `baseline_lung_mae_hu`, `model_lung_mae_hu`, `baseline_overlap_mae_hu`, `model_overlap_mae_hu`, plus a `metrics` block with the macro means under the same keys. |
| **Environment variables** | `LUNGTWIN_CHECKPOINT`, `LUNGTWIN_PYTHON`, `LUNGTWIN_DEVICE`. Optional: `LUNGTWIN_DATA_DIR` (default `<repo>/demo_data`), `LUNGTWIN_ML_ROOT`, `LUNGTWIN_MODEL_TIMEOUT`. |
| **Model available when** | The checkpoint file exists, `src/model.py` exists, and the configured Python can import torch, scipy, SimpleITK and pydicom. |

If your CLI or output format changes, tell us. Only `model_adapter.py` would change, not the UI.

## 3. Kai's checklist (in order)

**Before December 5 if possible.** PowerShell, from `D:\LungTwin`.

### 1. Update and install the app dependencies (about 5 min)

```powershell
git switch main; git pull
.\.venv\Scripts\python.exe -m pip install fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1 pytest==8.3.5
Set-Location frontend; npm install; npm run build; Set-Location ..
```

This needs Node 18+. If you can't install Node, tell us and we'll send a prebuilt `frontend/dist`.

### 2. Start the app with the real checkpoint (about 5 min)

```powershell
$env:LUNGTWIN_CHECKPOINT = "D:\LungTwin\models\cohort150.pt"
$env:LUNGTWIN_PYTHON = "D:\LungTwin\.venv\Scripts\python.exe"
$env:LUNGTWIN_DEVICE = "cuda"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
```

Open `http://localhost:8000`. The header should say **"Model connected · cohort150.pt on cuda"**.
If it says "Model unavailable", send us the reason it shows.

### 3. Import 2–3 held-out cases (about 15 min)

Pick patients from the cohort150 test split, ideally with visible change. For each one:

```powershell
.\.venv\Scripts\python.exe -m src.model data\processed\<series>.npz D:\tmp\forecast.npz --checkpoint models\cohort150.pt --device cuda
.\.venv\Scripts\python.exe backend\scripts\import_case.py --processed data\processed\<series>.npz `
  --case-id heldout-01 --label "Held-out case 1" --forecast D:\tmp\forecast.npz `
  --checkpoint models\cohort150.pt --metrics reports\cohort150\metrics.json --patient-id <NLST id>
```

The patient ID is used only to find that patient's metrics row. It isn't stored. Case data goes to
`demo_data/` and stays out of Git.

### 4. Check in the browser (about 10 min)

- Press **Run model** on an imported case. The badge should show the checkpoint and the run time on
  cuda.
- Check that the forecast lines up with the earlier scan in all three planes.
- Check orientation against your QC PNGs: anterior up in axial, superior up in coronal and sagittal,
  and patient left on the screen's right.
- Note anything wrong. Fixes belong in `backend/app/model_adapter.py` or `geometry.ts`, not in `src/`.

### 5. Run the backend tests on your PC (1 min)

```powershell
Set-Location backend; ..\.venv\Scripts\python.exe -m pytest -q; Set-Location ..
```

### 6. Reply with the decisions in section 4.

## 4. Decisions and information needed from Kai

1. **Checkpoint:** is `models/cohort150.pt` the demo checkpoint? What is its SHA-256
   (`Get-FileHash models\cohort150.pt`)?
2. **Numbers to present:** the app shows the 150-patient-expansion table from your report:
   - Lung MAE: copy 86.61 → model 74.30 HU, on 12 patients
   - Full-overlap MAE: 91.11 → 80.21 HU
   - Surface distance: tied

   Confirm this is the headline. Also confirm that `reports/cohort150/metrics.json` exists with
   per-patient rows. If you update the report, update `backend/app/reported_results.json` in the same
   commit; the test will remind you.
3. **Demo cases:** which 2–3 held-out patients should we show?
4. **Demo machine:** will the demo run on your PC, with the data staying local? Is Node available
   there?
5. **Crops:** will any model you plan to use output a crop instead of the full grid? The app already
   supports it.
6. **Nodule markers:** is it OK to show the Zenodo nodule point annotations as display-only markers?
   They never enter the model.
7. **README:** is it OK to add a short "Run the demo app" section to your README that links to
   `docs/HANDOFF.md`?

## 5. Ownership going forward

- **Kai:** data, preprocessing, training, evaluation, checkpoints, `reports/`, and the model CLI
  contract.
- **Product side:** `backend/`, `frontend/`, `docs/`.
- **Interface changes:** update `docs/integration-contract.md` first, then the adapter.
- **Rules both sides keep:**
  - Never show synthetic or baseline output as a prediction.
  - Show only metrics you measured.
  - No patient uploads or accounts.
  - No CT data, volumes or weights in Git.
