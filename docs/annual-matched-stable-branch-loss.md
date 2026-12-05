# Matched annual stable-branch loss comparison

Both arms used the same 18 eligible annual training pairs, seed 42, original rigid registration,
baseline-centered patches and cohort150 starting weights. AdamW used a learning rate of 5e-5,
batch size one and 160 updates with BF16 autocast. The control used boundary-weighted HU loss.
The preservation arm added the fixed 0.5 baseline-agreement term on automatically matched
stable branch voxels. Inference used baseline CT only. Patient and series separation was checked.
The 96-patient confirmation and 14-pair new-lesion reserves were excluded.

Starting SHA-256: `80e962f5f0d9e05b8f847ed69ab061e78cde5c04e15a6956bfecda15292abf94`.

| Arm | CUDA smoke | Train seconds | Peak allocated MiB | Checkpoint SHA-256 |
|---|---|---:|---:|---|
| control | Forward/backward passed | 14.77 | 1935 | `0f6b2d2f50a4411c451797d08009e7fedd4992eeb299585b217c1446389e74c3` |
| preservation | Forward/backward passed | 13.45 | 1935 | `63428b6c2a84978cbfe3367ecea893cc61796cc9ebed5415b737fdea904a8053` |

The retrained preservation checkpoint was byte-identical to the published experimental
checkpoint. Existing preservation segmentation caches were replayed after checking each
recomputed forecast CT against the cached source. Each comparator was scored on common
physical patches, valid coverage and the same automatic segmenter and scoring code.
Peripheral points are at least 35 mm from the lateral patch center. Recall and precision
use a 2 mm centerline tolerance against automatic native follow-up reference centerlines.
Dice uses the fine-grid follow-up masks. HU MAE covers the entire valid patch.

| Metric | Paired N | Matched control | Preservation | Half-strength | Annual | Copy-forward |
|---|---:|---:|---:|---:|---:|---:|
| airways recall | 8 | 32.99% | 42.19% | 40.65% | 11.48% | 41.27% |
| airways precision | 8 | 48.81% | 48.21% | 48.42% | 43.40% | 47.19% |
| airways dice | 8 | 45.38% | 46.04% | 45.93% | 32.36% | 45.81% |
| vessels recall | 8 | 35.72% | 42.46% | 42.16% | 19.69% | 44.08% |
| vessels precision | 8 | 44.26% | 44.92% | 44.68% | 39.95% | 44.53% |
| vessels dice | 8 | 49.44% | 50.69% | 50.69% | 36.21% | 50.33% |
| HU mae_hu | 8 | 88.61 | 95.66 | 92.82 | 88.91 | 102.52 |

Deltas are oriented so positive favors preservation. Intervals are paired patient bootstrap
95% intervals. Eight previously inspected validation patients make these exploratory estimates.

| Metric | Comparator | Mean gain | 95% interval | Wins / losses / ties |
|---|---|---:|---:|---:|
| airways recall | control | +9.20 pp | +5.99 to +12.85 pp | 8 / 0 / 0 |
| airways recall | Copy-forward fine | +0.92 pp | -0.54 to +3.37 pp | 3 / 5 / 0 |
| airways precision | control | -0.60 pp | -4.05 to +2.33 pp | 5 / 3 / 0 |
| airways precision | Copy-forward fine | +1.02 pp | +0.13 to +2.18 pp | 5 / 3 / 0 |
| airways dice | control | +0.67 pp | -1.76 to +4.50 pp | 2 / 6 / 0 |
| airways dice | Copy-forward fine | +0.24 pp | -0.32 to +0.78 pp | 7 / 1 / 0 |
| vessels recall | control | +6.74 pp | +4.93 to +9.07 pp | 8 / 0 / 0 |
| vessels recall | Copy-forward fine | -1.61 pp | -2.66 to -0.85 pp | 0 / 8 / 0 |
| vessels precision | control | +0.66 pp | -1.47 to +2.85 pp | 6 / 2 / 0 |
| vessels precision | Copy-forward fine | +0.39 pp | -0.23 to +1.02 pp | 5 / 3 / 0 |
| vessels dice | control | +1.25 pp | -0.03 to +2.88 pp | 6 / 2 / 0 |
| vessels dice | Copy-forward fine | +0.35 pp | +0.14 to +0.56 pp | 7 / 1 / 0 |
| HU mae_hu | control | -7.05 HU | -9.00 to -5.26 HU | 0 / 8 / 0 |
| HU mae_hu | Copy-forward fine | +6.85 HU | +5.37 to +8.48 HU | 8 / 0 / 0 |

## Decision

Keep the preservation loss experimental. It improved recall in all eight patients for both structures against the matched control, but lost vessel recall to copy-forward in all eight and increased CT error against the control in all eight. All stretch metrics were below target. The next comparison should measure change-region effects on independently labeled, exact-series pairs before any promotion.

- airways recall: +9.20 pp vs matched control and +0.92 pp vs copy-forward, oriented so positive favors preservation.
- vessels recall: +6.74 pp vs matched control and -1.61 pp vs copy-forward, oriented so positive favors preservation.
- airways precision: -0.60 pp vs matched control and +1.02 pp vs copy-forward, oriented so positive favors preservation.
- vessels precision: +0.66 pp vs matched control and +0.39 pp vs copy-forward, oriented so positive favors preservation.
- HU mae_hu: -7.05 HU vs matched control and +6.85 HU vs copy-forward, oriented so positive favors preservation.

- control: 8/8 scored, 0 exclusions, 484.0 scoring seconds summed across cases, 2310 MiB peak measured CUDA allocation.
- preservation: 8/8 scored, 0 exclusions, 43.9 scoring seconds summed across cases, 618 MiB peak measured CUDA allocation.

The published NLSTx nodule table audit found 0 same-lesion links
on both exact series. No independently verified branch-change labels were located for these pairs.
Change preservation remains unmeasured. Automatic masks reflect segmenter and alignment behavior.
Full-volume tiled inference was skipped because independent change-region evidence was unavailable.
The demo checkpoint remains cohort150. An independently annotated validation cohort and
independent full-volume confirmation are required before considering promotion.

Stretch targets were 75% peripheral airway recall, 70% peripheral vessel recall, and 70%
precision for each structure, with gains over copy-forward.

From the existing local selective trial cache run

```powershell
Set-Location D:\LungTwin
$env:TOTALSEG_HOME_DIR = 'D:\LungTwin\models\totalsegmentator'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
$env:ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = '4'
.\.venv\Scripts\python.exe -m src.matched_branch_loss train
.\.venv\Scripts\python.exe -m src.matched_branch_loss score
```
