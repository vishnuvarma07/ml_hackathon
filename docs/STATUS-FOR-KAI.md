# LungTwin demo: status and Kai's checklist (updated December 6, 2026)

Demo day: **December 7**. Research prototype, not a clinical tool.

## Kai: what to do next (before the December 7 demo)

Everything below is on `main`. Nothing on the app side is waiting on new code; it is waiting on your real
packages and a run on your PC. Do these in order and send back the short report in step 7.

1. **Update and start.** `git switch main && git pull`, then in `frontend/`: `npm install` and `npm run build`.
   Start the app as before with `LUNGTWIN_CHECKPOINT` pointing at `cohort150.pt`, `LUNGTWIN_DEVICE=cuda` and
   `LUNGTWIN_PYTHON` at your `.venv` python (it must import `skimage` for the live surface).
2. **Add `finding_id`s to your nodule markers** for **Verified growth** and **Stable control**: the same id in
   the baseline and follow-up marker files for the same nodule, follow-up points already registered to the
   baseline grid (format in the next section). Files without ids still load, but nothing can be linked.
3. **Import the three packages** with their `layers.json`, adding the two marker files as
   `{"role": "earlier", "layer": "nodule_markers", "file": "...", "segmentation": "reviewed annotation (source)"}`
   and the same with `"role": "actual"`:

   ```powershell
   .\.venv\Scripts\python.exe backend\scripts\import_demo_package.py --package <folder> --case-id <id> --label "<label>" --layers <folder>\layers.json
   ```

4. **Run the three checks from section 2 of [NODULE-VIEWER-HANDOFF.md](NODULE-VIEWER-HANDOFF.md):**
   - **Verified growth:** pick the finding, **Jump to baseline nodule** and **Jump to actual nodule**; both land
     on the nodule; compare the forecast panel at the same slice (expect a faint or absent nodule there).
   - **Stable control:** after **Jump to baseline nodule**, the follow-up marker reads as off-slice (dashed ring,
     distance shown); **Jump to actual nodule** lands on the opacity and reads "on this slice".
   - **Typical:** in **3D + slices**, check outer surface, airways and vessels for every role: Isolate, lung
     opacity, Reset layers, linked rotation and the cut plane; the CT stays usable if a layer is missing.
5. **If the jump buttons say "direction is not the identity matrix",** your NPZs carry a non-identity
   `direction_xyz`. Jumps are deliberately off in that case; tell me which cases, and do not demo the jumps on
   them.
6. **Live forecast check (P1):** on a case that is not Typical, press **Run forecast**. The forecast badge should
   read "Live forecast · cohort150.pt · … · run at <time>" with a lung surface in 3D; **Packaged** and back
   both work. Saved airway/vessel layers keep their own labels.
7. **Report back,** per case: anything missing (package file, layer, marker), any UI behaviour that looked wrong
   (with a screenshot), any provenance label that was wrong, and how long Run forecast took on CUDA.

For the demo itself, keep to section 3 of the handoff: baseline, annual forecast and actual follow-up; 3 and 6
months stay disabled; markers are for inspection only, with no follow-up alerts.

## Nodule navigation (NODULE-VIEWER-HANDOFF.md section 1): done, merged into `main`

A **Findings** bar under the slice sliders: pick a finding, **Jump to baseline nodule** / **Jump to actual
nodule**, and the signed distance of each marker from the current slice of the active plane. Markers are
drawn on the CT slices (solid = on this slice, dashed = projected, with distance). Details and conventions:
contract section 10.

**What you need to add to your packages:** a `finding_id` on each marker, the same id in the baseline and
follow-up marker files for the same nodule, e.g.

```json
{"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [x, y, z], "label": "Verified growth N1", "finding_id": "N1"}]}
```

Import them as the `earlier` and `actual` `nodule_markers` layers in `layers.json` (follow-up points already
registered to the baseline grid). Files without `finding_id` still load; each marker is then its own finding.

**Checked on the Mac** (synthetic only): the handoff acceptance numbers as automated tests (9 pass), 14 backend
tests, `tsc` and build; in the browser, the synthetic case gives +5.1 mm off the baseline coronal slice and
−0.9 mm after the follow-up jump, disables the follow-up jump for a baseline-only finding and for a marker in
the uncovered top slices, and keeps 3D working.

**Your direction matrices matter:** jumps are enabled only when the case's `direction_xyz` is the identity. If
your NPZs carry a non-identity direction, the bar says so and the buttons stay off. Tell me if that is the
case for Verified growth, Stable control or Typical.

**Not done here:** section 2 (the three real-package checks on your PC, steps 2–5 above) and section 3 (demo wording). The
offline growth score is not in the app, as the handoff says.

## P1 from VISHNU-APP-IMPLEMENTATION.md: done, merged into `main`

After **Run forecast**, the backend runs your `python -m src.mesh` on the new forecast and shows that
surface in the forecast panel. Forecast CT, surface and provenance share one revision ID
(contract section 9).

| Brief item | Status |
|---|---|
| Surface from `lung_mask` + `src.mesh` on the live output, run with `LUNGTWIN_PYTHON` | Done |
| Crop forecast: CT crop still shown, surface marked unavailable with the reason | Done |
| Run folder per revision, atomic `latest.json` pointer; old live metadata and precomputed cases still read | Done |
| Surface failure: new CT shown with **Live surface unavailable: …**; inference failure keeps the last view | Done |
| Volume and mesh refresh after a run; cache keyed by case + revision; stale requests get `409` | Done |
| "Previous run shown while the new forecast runs" while inference runs | Done |
| **Latest run / Packaged** toggle in the viewer bar so the precomputed comparison is always one click away | Done |

Checked on the Mac with the synthetic case, a stand-in model (copies the input; no torch here) and
**your real `src/mesh.py` + `preprocess.py`**: 34,858-vertex surface in 3.9 s, shown in the forecast
panel with the run time; a second run replaced it; breaking the mesh step showed the unavailable
message with the new CT; Packaged showed the fixture. 13 backend tests pass; `tsc` and the build pass.

**Not checked: your real checkpoint on CUDA** (step 6 of the list at the top). On your PC, please:

1. `git switch main && git pull`, then start the app as before.
2. Run forecast on the **second** real case (keep the typical one as the precomputed fallback).
3. Check the forecast panel shows "Live forecast · cohort150.pt · … · run at <time>" and a lung surface
   in 3D. The `run.json` in `demo_data/cases/<id>/predictions/runs/<revision>/` should show the surface
   status and the same revision the page requested.
4. Click **Packaged** and back to confirm both views work.

## P0 from VISHNU-APP-IMPLEMENTATION.md: done, merged into `main`

| Brief item | Status |
|---|---|
| Header: Case, Timeline, Run forecast; provenance visible; 3/6 mo disabled with an accessible explanation, nothing interpolated | Done |
| Columns **Baseline CT / 12-month model forecast / Actual follow-up CT**; CT slices by default; view, plane and overlay controls next to the viewer; one column at narrow widths, no horizontal scroll | Done (checked at 700 px) |
| Rarely used controls collapsible ("Display options and keyboard help"); **How to read this** with your wording; tooltips on hover **and keyboard focus**; text for loading/missing/error states | Done |
| Compact case scores, "lower is better", labeled as the **packaged precomputed forecast**, flagged when a live run is shown; "copy-forward had lower error on this case" when true; full table in **Evaluation results** | Done |
| **Change vs baseline** (signed, shared limits), **Forecast error** → **Copy-forward error** when the middle pane is copy-forward; disabled with a reason when there is no actual scan | Done |
| Layer system: lung surface, airways, pulmonary vessels; slots for nodule markers (points) and ribs/spine; toggle, **Isolate**, **Reset layers**, **Show lung surface**, lung opacity; same colour per layer in every panel, provenance in text (Baseline / Observed follow-up / Forecast-derived / baseline reference); "Vessels unavailable for this forecast"-style notes | Done |
| Shared camera, cut plane, LPS mm, no per-mesh centring; layers fetched on demand in 3D, keyed by case and forecast revision, stale requests aborted, replaced geometry disposed; WebGL failure leaves CT slices working | Done |
| Backend layer catalog, `GET /api/cases/{id}/meshes/{role}/{layer}`, legacy `meshes` compatible, path checks, `layers.json` import with required metadata | Done (contract section 8) |
| P1 live forecast surface | Done (see the P1 section above) |

### Checks run

On this Mac with the **synthetic fixture only** (a phantom with airways, vessels, one SYNTHETIC marker, a
forecast without vessels, and a second synthetic case without a forecast or vessels):
- 10 backend tests: legacy compatibility, missing and invalid layers, path escape, unknown ids, markers,
  baseline reference surviving a live run, forecast-derived layer hidden, importer rejecting a forecast layer
  without `forecast_revision`.
- Strict TypeScript build.
- In the browser: toggle, Isolate, Show lung surface, Reset, opacity; missing-layer notes; switching cases shows
  and fetches only the new case's layers (a race that fetched the old catalogue was found and fixed); WebGL
  blocked → message plus working CT; 700 px layout; tooltip on focus; Copy-forward error label.

**Not checked (needs your PC):** everything on `Annual holdout (typical)`, real anatomy assets, orientation
against source slices, and the live run.

### What you need to supply for anatomy

Per demo case, add to the `src.package_demo` output folder:
1. PLY meshes in `src.mesh.write_mesh` format (binary little-endian, LPS mm), e.g. `earlier_airways.ply`,
   `actual_airways.ply`, `earlier_vessels.ply`, `actual_vessels.ply`, plus forecast-derived ones if you have them.
2. Optional reviewed nodule markers: `nodules.json` = `{"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [x, y, z], "label": "..."}]}`.
3. A `layers.json` listing each file with `role`, `layer`, `segmentation` (method), and `forecast_revision` for
   forecast-derived files, or `derived_from: "earlier"` for a baseline reference. Full format:
   `python backend/scripts/import_demo_package.py --help`.

Then re-import:

```powershell
git switch main; git pull
Set-Location frontend; npm install; npm run build; Set-Location ..
.\.venv\Scripts\python.exe backend\scripts\import_demo_package.py --package D:\LungTwinDemo\typical --case-id typical --label "Typical example"
.\.venv\Scripts\python.exe backend\scripts\import_demo_package.py --package D:\LungTwinDemo\failure --case-id failure --label "Copy-forward performed better"
```

Use the "Copy-forward performed better" label only if that case's saved scores really show it (the case
summary says "copy-forward had lower error on this case" when they do). Otherwise keep "weakest result".

Then run the acceptance list in VISHNU-APP-IMPLEMENTATION.md on `typical` (3D linking, cut plane through
a landmark in all three axes, L/R and S/I orientation, hatch) and, with your anatomy files, isolate airways and
vessels and bring back the lung surface.

---

## Update, December 4: your UI brief is implemented

Built from [UI-MOCKUP-FOR-VISHNU.md](UI-MOCKUP-FOR-VISHNU.md) and [ML-EXPERIMENT-STATUS.md](ML-EXPERIMENT-STATUS.md):

| Brief item | Status |
|---|---|
| Timeline: Baseline · 3 mo · 6 mo · 12 mo | Done. 3 and 6 mo are visibly disabled ("no model output or evaluation"). Baseline shows the earlier CT alone. |
| View: CT slices · 3D + slices | Done. 3D shows lung surfaces (Kai's PLY) for earlier, forecast and actual, with the linked CT slice under each. |
| Linked camera | Done. One shared camera: rotate/pan/zoom in any panel moves all of them. "Reset view" restores anterior view, superior up. |
| Cut plane ↔ CT slice | Done. Pick axial/coronal/sagittal; move it with the slider, ↑/↓, or Alt + drag / Alt + scroll on a 3D panel. Surfaces are clipped at the same LPS-mm position as the CT slice below. |
| Direction labels | Done (S/I/A/P/R/L on every 3D panel). Meshes are labeled "Lung surface (automatic mask)". |
| Signed change scale; forecast error with its own scale, hidden outside coverage | Done. "Change vs earlier" (blue/orange, ±100…±500 HU) and "Forecast error" (magenta, 50…400 HU, only where `covered` = 1). |
| Copy-forward toggle, crosshair, windows, coverage hatching, provenance labels, running state | Kept. Button is now "Run forecast"; the earlier CT stays visible while it runs. |
| Metrics: case scores vs copy-forward; cohort results with counts | Done. Results table quotes your five endpoints with their denominators and outcomes (whole-lung better; surface not better; nodule regions not better; growth inconclusive; new lesions a limitation). A test fails if any number is not in `ML-EXPERIMENT-STATUS.md`. The whole-lung row is also a headline above the viewer. |
| Demo cases from `src.package_demo` | Done: `backend/scripts/import_demo_package.py` imports a `typical` / `failure` folder as-is (volumes, coverage, 3 meshes, per-case metrics, checkpoint SHA-256). |

Verified on the Mac with the synthetic phantom only (8 backend tests, strict build, browser check of every
item above). **Not yet verified on real data**: the demo-acceptance steps in your brief need your PC.

### Your new checklist (replaces step 3 below)

```powershell
git switch main; git pull
.\.venv\Scripts\python.exe -m pip install fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1 pytest==8.3.5
Set-Location frontend; npm install; npm run build; Set-Location ..
.\.venv\Scripts\python.exe -m src.package_demo --output D:\LungTwinDemo
.\.venv\Scripts\python.exe backend\scripts\import_demo_package.py --package D:\LungTwinDemo\typical --case-id typical --label "Held-out case: typical result"
.\.venv\Scripts\python.exe backend\scripts\import_demo_package.py --package D:\LungTwinDemo\failure --case-id failure --label "Held-out case: weakest result"
$env:LUNGTWIN_CHECKPOINT = "D:\LungTwin\models\cohort150.pt"; $env:LUNGTWIN_PYTHON = "D:\LungTwin\.venv\Scripts\python.exe"; $env:LUNGTWIN_DEVICE = "cuda"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
```

Then run your demo acceptance at `http://localhost:8000`:
1. Open `typical`, switch to **3D + slices**, rotate each panel (they move together).
2. Move the cut plane across a landmark (carina, aortic arch, diaphragm dome) and check the CT slice below
   shows the same place. Do it for all three planes.
3. Check orientation: anterior up in axial, superior up in coronal/sagittal, patient left on screen right;
   in 3D the "Reset view" is anterior with S up and L on the right.
4. In CT slices on `typical`, check the hatched uncovered region on the actual follow-up.
5. Press **Run forecast** once (badge: "Live forecast · cohort150.pt · …s on cuda"). Note: this replaces
   the precomputed forecast, so its stored surface is hidden for that case. Keep `failure` (or a re-import
   of `typical`) as the labeled precomputed case for the live demo.

Remaining questions for you: is "Held-out case: weakest result" OK to
show as an honest failure case? Is `D:\LungTwinDemo` outside the repo (it must stay out of Git)?

---

## Earlier status (December 3)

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
