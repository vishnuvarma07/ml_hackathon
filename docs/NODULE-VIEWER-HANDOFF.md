# Nodule navigation and annual demo handoff

Vishnu can paste this brief into Codex with the shared repository open. Start from current main. The layer catalogue, isolation controls, precomputed import, and revision-linked live lung mesh are already implemented upstream. Keep those paths and validate the real packages on Kai's PC. The new implementation priority is nodule navigation across baseline, forecast, and actual CT.

## 1. Add finding navigation

- Reuse the role-scoped nodule marker layer in the [integration contract](integration-contract.md). A finding needs a stable local finding ID linking the earlier and actual markers, role, provenance, and XYZ point in LPS millimeters. Support optional marker metadata while keeping existing point assets readable. The actual marker is registered into the display reference frame and labeled as observed. It stays in the evaluation view and must never enter a forecast request.
- Provide **Jump to baseline nodule** and **Jump to actual nodule**. Earlier and observed follow-up have independent references. A forecast panel may show a clearly labeled baseline reference. An actual marker does not represent a predicted detection. A point marker does not represent a segmented nodule or measured sphere.
- Keep **Shared location** as the default comparison. A jump selects the intended role's reference coordinate on the shared grid and updates all linked panes. If a future per-role centering mode is added, label it separately because each panel would show a different physical slice.
- Calculate XYZ voxel coordinates using the inverse reference affine: inverse(direction) times (LPS point minus origin), divided elementwise by spacing. Round XYZ once, then convert explicitly to the viewer's ZYX ordering. Keep the three cursor indices when changing planes. Check bounds and role-specific valid coverage. Disable a jump or show a clear unavailable status when the point is outside valid coverage. Avoid snapping to an unrelated voxel.
- Show signed off-plane distance with a stated normal convention. Use the physical plane normal, including scan direction if supported, and the physical slice point. Distinguish the on-slice marker from an off-plane projection. If this release supports only identity direction for linked cuts and jumps, enforce that on import or explicitly disable unsupported controls. Carry direction through the API and test flipped and oblique fixtures before enabling general affine support.
- Start with frontend/src/App.tsx, Viewer.tsx, SlicePanel.tsx, geometry.ts, api.ts and backend/app/cases.py. Preserve the existing display-only marker layer, synchronized cameras, rendering fallback, and stored versus live revision rules.

### Synthetic acceptance case

Use a synthetic grid with identity direction, LPS origin [0, 0, 0], isotropic 2 mm spacing, and at least 32 voxels per axis. Place the baseline marker at [20.0, 20.0, 20.0] mm and actual marker at [24.4, 29.1, 24.8] mm. The baseline jump must select XYZ [10, 10, 10]. The actual jump must select XYZ [12, 15, 12]. For a positive LPS Y coronal normal, the actual marker should report +9.1 mm off the baseline coronal slice and -0.9 mm after its own jump. Switching to axial or sagittal must retain the 3D cursor and recompute the distance. Add missing-marker and outside-coverage cases. If arbitrary direction is supported, add a flipped fixture and an oblique fixture with a known affine and plane.

## 2. Validate the local real packages

Kai supplies the precomputed **Verified growth**, **Stable control**, and **Typical** packages locally. The data and their case-level measurements stay on Kai's PC. This commit gives the behavior to implement, acceptance checks, and demo language. The app can be developed against synthetic fixtures before local asset loading.

- **Verified growth.** Check that the linked references can be located on baseline and actual. Compare both with the forecast in matched CT slices. The demonstrated limitation is a faint or absent nodule at the marked forecast location on the reviewed slices. Exterior lung shape and a visually smooth forecast cannot establish lesion accuracy.
- **Stable control.** Show that the actual marker can be off the baseline-centered plane after rigid alignment. Verify that its own jump lands on the intended opacity. The view should make the distinction between off-plane anatomy and an apparent change clear.
- **Typical.** On current main, load the packaged outer surface, airway, and pulmonary vessel layers for every available role using the existing layer contract. Verify each isolate control, shell opacity, reset, linked rotation, and shared clipping. Confirm that CT stays usable with a missing or invalid layer. Show combined pulmonary vessels using the supplied layer; separate artery and vein controls require separate assets. Confirm a fresh live forecast displays its own revision-linked exterior mesh, while saved internal layers retain their own provenance.
- Test the real packages on Kai's PC. The previous local preview was built from an older checkout, so missing layer controls in that preview are not evidence of a bug in current main.

## 3. Demo language and scope

Use baseline, annual forecast, and actual follow-up. Keep 3- and 6-month forecasts unavailable until validated. Explain copy-forward as the earlier scan carried forward unchanged. Keep the current annual checkpoint and present the CT examples as a research comparison. A verified baseline marker is for inspection, and the app should not issue patient follow-up alerts.

If asked about the offline growth study, the size-plus-axial-CT ensemble caught 6 of 16 growers versus 3 of 16 for size alone at three false alerts each, on matched development data. It missed 10 of 16 growers at that setting. Independent confirmation remains pending. The offline growth score and signed size-change work are separate from the rendered CT forecast. Neither is part of this handoff.

Deliver a small app change for nodule navigation and synthetic acceptance tests. Then run the three real-case checks locally and record any missing package or layer, UI behavior, and provenance issue separately.
