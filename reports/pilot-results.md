# LungTwin real CT pilot

Run on the RTX 3060 Ti with PyTorch 2.12.1+cu126. The residual U-Net was trained from scratch using seed 42, 48³ patches, batch size 1, width 12, AdamW at 0.0003, and 500 mixed-precision updates. Fixed validation patches select the checkpoint. The baseline is T0 clipped to [-1000, 400] HU. T1 is independently rigidly aligned to the T0 grid to construct the target.

## Six-patient pilot

All six T0/T1 pairs passed the final automated checks and visual QC. Two training pairs initially failed the earlier-scan lung mask because air joined the scan boundary; both passed with a slice-wise fallback and bounded hole filling. The original split was retained. Training used 4 patients, validation used 1, and testing used 1. Lung-mask coverage by the T1 field of view was 97.1–100.0% after registration.

| Test patients | Lung MAE, copy / model (HU) | Full-overlap MAE, copy / model (HU) |
|---:|---:|---:|
| 1 | 78.88 / 71.96 | 82.56 / 79.83 |

Training took 10.4 s, including loading train/validation arrays, with 105.3 MiB allocated and 126 MiB reserved by PyTorch at peak. On a 165 × 151 × 151 real volume, T0 DICOM preprocessing took 1.93 s and the standalone model command took 4.97 s including process startup and writing NPZ. The latter used 45.9 MiB allocated and 54 MiB reserved by PyTorch. These timings exclude transfer, queueing and rendering.

## Expanded pilot

The scoped download contained 12 patients, 24 series and 3,314 DICOM slices (1.63 GiB extracted). All six original split assignments were preserved. Of 12 pairs attempted, 11 passed QC and one training pair was rejected. Its T0 had a 5.0 mm gap between two slices in a series otherwise spaced at 2.5 mm. The final run used 7 training, 2 validation and 2 test patients.

| Group | Lung MAE, copy / model (HU) | Full-overlap MAE, copy / model (HU) |
|---|---:|---:|
| Two-patient mean | 126.52 / 116.00 | 113.93 / 108.36 |

Both held-out patients had lower lung MAE with the expanded checkpoint. Errors remained substantial in the more difficult case, especially around anatomy that differs between the aligned scans. The earlier held-out patient remains part of the expanded test split, so the two cohorts' results overlap.

Training took 11.34 s, with 105.3 MiB allocated and 126 MiB reserved at peak. The best validation checkpoint was step 350 of 500. The expanded checkpoint produced a real 165 × 151 × 151 forecast with geometry identical to its T0 and aligned T1. The full forecast command took 4.77 s including startup and NPZ output, with 45.9 MiB allocated and 54 MiB reserved. Local figures for both test cases show the matched axial slices and absolute errors. The real images, per-patient results and checkpoint stay on the local machine.

## Interpretation

The primary metric is per-patient MAE in clipped HU within the earlier heuristic lung mask and the later scan's field of view. Macro averages weight each patient equally. Absolute-error maps share a fixed HU scale. Rigid alignment leaves breathing and acquisition differences, the mask is approximate, and the visibly smoother output can lower MAE while losing detail. The cohort is small and selected via nodule-annotation metadata. The results establish an end-to-end research workflow. They do not establish reliable disease forecasting, diagnostic performance, or generalization.

## Larger-cohort updates

The 60-patient run accepted 58 pairs and trained from scratch on 34 patients for 6,000 updates with 64³ patches. Full-volume validation selected step 2,250. The 84-patient run accepted 82 pairs and fine-tuned the selected weights on 50 patients for 3,000 updates. Validation selected step 2,400. The two rejected cases remained in their original training split and were excluded for irregular slice geometry.

| Fresh test cohort | Copy T0 lung MAE | Starting comparison | New checkpoint |
|---|---:|---:|---:|
| 10 fresh patients after the 60-patient run | 104.29 HU | 93.76 HU (demo model) | 90.54 HU |
| 4 different fresh patients after the 84-patient run | 184.41 HU | 165.98 HU (60-patient model) | 164.15 HU |

The comparisons are paired within each row. Mean lung-surface distance from heuristic masks was 2.25 mm for copy T0 and 2.27 mm for the 60-patient forecast on the first cohort. On the second cohort it was 3.27 mm for copy T0 and 3.33 mm for the fine-tune. Both intensity forecasts improved over their starting comparisons. The outer-surface metric did not beat copying T0. Lesion preservation and clinical usefulness remain unmeasured.

## 150-patient expansion

Downloaded 300 series from 150 patients, totaling 21.87 GiB of DICOM data. Six pairs failed slice geometry QC. The accepted cohort contains 86 training, 30 validation, and 28 held-out patients. The final benchmark includes the 12 QC-passing test patients who were absent from the earlier 84-patient cohort.

The fine-tune started at the 84-patient checkpoint and completed 4,500 updates with 64³ patches. Full-volume validation improved from 96.68 to 96.08 HU and selected step 4,500.

| Method on the same 12 patients | Lung MAE | Full-overlap MAE | Mean surface distance |
|---|---:|---:|---:|
| Copy T0 | 86.61 HU | 91.11 HU | 2.084 mm |
| 84-patient checkpoint | 75.78 HU | 81.44 HU | 2.098 mm |
| 150-patient checkpoint | 74.30 HU | 80.21 HU | 2.079 mm |

The new checkpoint had lower lung MAE than copy T0 on all 12 patients and lower MAE than the previous checkpoint on 9 of 12. Surface metrics use automatically extracted masks. The new mean surface distance was effectively tied with copying T0, and its 95th-percentile surface distance was slightly higher than the copy baseline. These results support an intensity-forecast improvement. They do not establish better lung boundary accuracy, lesion preservation, or clinical usefulness.
