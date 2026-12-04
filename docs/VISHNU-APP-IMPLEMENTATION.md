# LungTwin app implementation brief for Vishnu

Paste this brief into Codex or Claude with the LungTwin repository open. Implement the app changes on a product branch based on current `main`. Start by inspecting the current code and preserve the existing annual demo flow. Hand off small, reviewable commits with the checks run and any gaps. The demo is December 7, 2026.

## Product goal and scope

Make the 12-month CT forecast easy to inspect inside the lung. A user should be able to compare the earlier CT, the model forecast, and the recorded follow-up, then isolate an anatomy layer and inspect it at the same physical location on the source slice. A clean comparison on one real case is the demo priority.

- **P0, demo path** · Simplify the viewer, explain the controls, and add anatomy layers to the existing linked 3D comparison when Kai provides the assets. Keep the precomputed annual case dependable.
- **P1, live mesh hookup** · Generate the outer lung surface for a fresh live forecast using the existing ML-side exporter. Finish and test this separately from the precomputed path. A live anatomy segmentation pipeline is outside this change.
- **Later** · Enable evaluated 3- and 6-month forecasts, additional anatomy, and lesion-risk features only when the data and model support those capabilities. Kai owns the model, medical data, labels, and evaluation. Vishnu owns the app and its presentation of supplied artifacts.

## Read this code first

| Area | Existing entry point |
|---|---|
| Page, case selection, fetching, forecast state | `frontend/src/App.tsx`, `frontend/src/api.ts` |
| Shared CT viewer, overlays and keyboard controls | `frontend/src/Viewer.tsx`, `frontend/src/SlicePanel.tsx` |
| Linked cameras, clipping and PLY handling | `frontend/src/Surfaces3D.tsx` |
| Case manifest, volume/mesh availability and validation | `backend/app/cases.py`, `backend/app/volumes.py` |
| Forecast and mesh routes, model process | `backend/app/main.py`, `backend/app/model_adapter.py` |
| Package import, test fixture and API tests | `backend/scripts/import_demo_package.py`, `backend/scripts/make_synthetic_case.py`, `backend/tests/test_api.py` |
| Existing lung surface exporter and artifact producer | `src/mesh.py`, `src/package_demo.py` |
| Current contract, UI behavior and measured results | [Integration contract](integration-contract.md), [original UI brief](UI-MOCKUP-FOR-VISHNU.md), [ML status](ML-EXPERIMENT-STATUS.md), [December 4 status](STATUS-FOR-KAI.md) |

The December 4 app already has linked cameras, cut-plane controls, CT change/error overlays, and precomputed surface loading. On Kai’s PC, `Annual holdout (typical)` rendered all three surfaces and moving the coronal slider updated all three displayed slices. The checkpoint `cohort150.pt` runs on CUDA; after **Run forecast**, the viewer currently hides the precomputed forecast surface because it belongs to a different artifact. Preserve this safeguard until the live mesh is genuinely paired with the new output. Keep Kai’s local datasets, cached masks, volumes, meshes, checkpoints, and patient-level results out of Git and out of any shared build artifact.

## P0. Clean up the page and explain the comparison

1. Put **Case**, **Timeline**, and **Run forecast** in the header. Keep the research-demo label and the live/precomputed/synthetic provenance visible. Baseline and 12 months are supported. The 3- and 6-month controls are visibly disabled with an accessible explanation. Do not interpolate annual volumes or display intermediate-looking meshes at those stops.
2. Keep the three comparison columns together with consistent titles **Baseline CT**, **12-month model forecast**, and **Actual follow-up CT**. Default to CT slices so the app opens quickly. Keep **CT slices / 3D + slices**, plane selection, and the overlay selector close to the viewer. Keep the three panes linked; at narrow widths, use a stacked or single-panel comparison that retains the shared slice location. Avoid page-wide horizontal scroll.
3. Keep **Layers** close to the 3D panels. Put rarely changed controls such as opacity refinements, window presets beyond the default, HU probe details and keyboard help in the appropriate collapsible sections. Keep slice navigation, orientation labels, coverage hatching and the reset control discoverable. Give icons accessible names and preserve keyboard focus. Convey unavailable, loading, and error states with text as well as color.
4. Show the case’s copy-forward and forecast HU scores together in a compact summary with “lower is better.” Put the detailed cohort table and endpoint-specific denominators in **Evaluation results**. Use the checked-in report values and provenance. Do not present case metrics from one forecast as scores for a different live output. If the saved results describe the packaged run, label them as such.
5. Provide these definitions in or near their controls. Tooltips should work with keyboard focus; a compact **How to read this** disclosure can repeat the definitions in one place.

| Control or label | Suggested user-facing text |
|---|---|
| Typical example | “A held-out case selected near the median model improvement over copy-forward.” |
| Copy-forward performed better | “A held-out case where copying the earlier scan had lower error than the model.” Keep the underlying case IDs stable. |
| Copy-forward | “Use the earlier scan as the forecast. Assumes no change.” It substitutes the middle volume and can reuse the baseline geometry with a copy-forward label. Leave the actual scan in the right pane. |
| Change vs baseline | “Where this scan is brighter or darker than the earlier scan.” Keep the signed HU legend and use shared limits for the two comparison panes. |
| Forecast error | “How far the forecast differs from the actual follow-up.” Show the absolute HU scale and only paint voxels with valid forecast and follow-up coverage. If an actual target is absent, disable the option and explain why. If the middle pane is showing copy-forward, label the overlay **Copy-forward error** or disable it there. |
| Automatic anatomy | “Outline estimated from the CT.” Add separate labels for **Baseline**, **Observed follow-up**, or **Forecast-derived** anatomy. |

## P0. Add an anatomy layer system

Use precomputed meshes for the demo. First support **lung surface**, **airways**, and **pulmonary vessels**. Design slots for **verified nodule markers** and optional **ribs/spine**. Add separate artery and vein controls only if Kai supplies reviewed separate labels. Do not load or fabricate unsupported layers. Nodules supplied as points should render as markers with a legend; only a supplied contour supports displaying a measured nodule surface. No lesion-location marks should be inferred from a bright overlay or shown as clinical alerts.

### Interaction

- Apply the user’s layer selections to all comparison panels. A layer absent from a panel should say, for example, “Vessels unavailable for this forecast,” without disabling the corresponding baseline or actual layer.
- Default to the lung surface, with internals available in the layer drawer. Every available layer has a visibility toggle and an **Isolate** action. Offer **Reset layers**, bring back the outer surface when requested, and support a simple lung-surface opacity control so internal geometry can be seen in context. Use consistent layer colors across panels and distinguish scan provenance with text.
- Reuse the existing coordinate transforms, shared camera state and CT cut plane for every layer. Keep mesh vertices in patient-space **LPS millimetres**. Do not center or normalize each mesh separately. Preserve orientation labels and shared camera reset, and verify that switching planes preserves the location in the other panes.
- Fetch layers on demand in 3D mode. Keep CT slices usable during mesh loading, on missing assets, and when WebGL cannot initialize. Avoid stale requests when switching cases or forecast runs. Dispose replaced Three.js geometries and materials and avoid re-fetching hidden layers until needed.

### Backend and artifact contract

- Extend the optional case manifest with a layer catalog indexed by scan role (`earlier`, `predicted`, `actual`) and by an allowlisted layer ID (`lung_surface`, `airways`, `pulmonary_vessels`; add optional IDs explicitly). Preserve the existing `meshes` format and route. Legacy files should appear as the `lung_surface` layer without repackaging.
- Use a distinct route such as `GET /api/cases/{id}/meshes/{kind}/{layer}` for new assets. Keep the existing case detail response compatible and extend it with layer availability and metadata, including label, units, geometry type, and provenance. Optional fields may include checkpoint hash, forecast run ID, and segmentation method. Reuse case-store path checks and PLY validation. Resolve only paths inside the case’s storage directory and never accept arbitrary paths from the client.
- Extend `import_demo_package.py` to accept optional layered assets with explicit metadata. Existing packages should still import unchanged. Kai will supply local PLYs and, where available, reviewed marker coordinates. Each asset should identify its case, scan role, coordinate frame, segmentation source, and forecast revision where applicable. A baseline vessel layer may be shown in the forecast view only as an explicit **Baseline reference** separate from forecast-derived anatomy.
- Start with a small synthetic fixture that has multiple distinguishable layers and one deliberately absent panel/layer. Keep the existing binary PLY contract. A real asset may be missing while the product implementation is reviewed; the fixture should cover the complete flow without any patient data.

## P1. Connect a live forecast to its lung surface

1. Keep the adapter’s current baseline-only CT input. After a live forecast returns a valid volume, use the existing `lung_mask` and `src.mesh` implementation to make its outer PLY using the output’s spacing, origin, and direction. Use the ML environment if the backend has a separate Python installation. Preserve crop offsets and avoid presenting an open or cropped surface as a complete lung. If the cropped case cannot be rendered honestly, leave the CT crop visible and explain why the mesh is unavailable.
2. Tie the forecast volume, mesh, and provenance to the same immutable job/revision ID. Prepare artifacts in a run-specific local directory and publish a single small latest-run pointer atomically on success. Preserve read support for existing precomputed cases and old live metadata. Avoid publishing the new CT with the old mesh; if meshing fails, the new CT can still be shown with an explicit **Live surface unavailable** state. If inference fails, keep the last successful view and report the error. Do not replace the archived benchmark case package.
3. Refresh both volume and mesh metadata after a successful forecast. Key cached geometry by case, layer, and revision. While inference is running, leave the baseline visible and label any previous forecast shown as the previous run. Keep a way to show the known-good precomputed comparison independently for the demo.
4. Validate on a synthetic case first. On Kai’s PC, exercise live inference and mesh generation on the second real case so the typical precomputed example remains available. Check that the response, CT and PLY carry the same revision, the scene refreshes without needing a manual reload, and current model provenance is visible.

## What to claim in the app

- Whole-lung HU improvement is the strongest annual result. The cohort150 model scored 115.19 HU versus 131.54 HU on 177 patients. Surface accuracy, lesion visibility, and growth are separate endpoints. Keep the tested denominators and limits with the numbers.
- For new lesions, the existing detector matched 2 of 69 labeled locations on both forecast and copy-forward and 53 of 69 on actual follow-up. This is a localized visibility result on labeled points. Do not turn it into whole-scan sensitivity, specificity, or a patient-level risk score.
- Existing growth is exploratory. The frozen patch model scored 1.327 mm against 1.375 mm for zero growth on 56 measurable comparisons, and the paired interval included zero. Some nodules were missed. Do not translate a forecast or overlay into “get this checked,” a follow-up recommendation, or reassurance about a finding. This build is a research comparison tool.
- Keep the internal-anatomy pilot separate from annual whole-volume results. On three validation patches, the fine-grid forecast recovered 40.8% of airway and 26.2% of vessel reference centerline points, versus 67.7% and 59.3% for fine-grid copy-forward. These are automatic-mask estimates. Do not imply that adding a 3D display improves prediction accuracy.

## Acceptance checklist

- [ ] Build the frontend with the locked dependencies and pass strict TypeScript checks. Run the backend test suite from `backend`. Add focused coverage for new manifest/mesh behavior, including legacy case compatibility, missing layers, invalid paths, and mixed or stale live revisions if P1 ships.
- [ ] In the synthetic fixture, verify layer toggle, isolation, reset, opacity, one missing layer, 3D failure fallback, and that switching cases can’t show layers from the previous case.
- [ ] In `Annual holdout (typical)`, see source badges, open 3D, rotate/pan/zoom, and verify the earlier, predicted and observed panes move together. Move the cut plane through a recognizable landmark in all three axes. Verify left/right and superior/inferior orientation against the source slices. Confirm the actual-scan field-of-view hatch stays visible.
- [ ] With Kai’s anatomy package, isolate airways and vessels and restore the outer surface without losing the selected patient-space location. If a forecast layer is missing, confirm the app identifies the gap and keeps the linked CT accessible.
- [ ] Toggle **Copy-forward**, **Change vs baseline**, and **Forecast error**. Check that the labels, unit scales and coverage rules match what is displayed. The baseline toggle must never change the actual follow-up pane. Verify disabled horizon controls, keyboard navigation, clear loading feedback, and a narrow-window layout.
- [ ] Confirm P1 on a separate case with the real checkpoint if included. If it is deferred, rehearse the 3D comparison on the precomputed typical case and live CT inference on a separate case. Preserve the precomputed path as the demo fallback.
- [ ] Before handoff, record which checks ran on the synthetic fixture versus Kai’s PC, remaining limitations, the commit URL, and the exact local startup and import commands. Check the staged diff for any patient data, images, volumes, meshes, model files, local paths containing patient identifiers, or credentials.
