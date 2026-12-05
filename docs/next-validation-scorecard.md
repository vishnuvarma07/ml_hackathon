# LungTwin follow-up validation

## Short-interval imaging

| Collection | CT series | Patients with date candidates | Candidate pairs |
|---|---:|---:|---:|
| CPTAC-LSCC | 213 | 1 | 3 |
| CMB-LCA | 2373 | 50 | 129 |
| CPTAC-LUAD | 406 | 1 | 2 |

The above are date and description matches. Treatment history, full thoracic coverage and paired screening nodule references remain unverified. Requiring both CMB-LCA descriptions to identify chest or lung and excluding PET descriptions leaves 50 candidates across 24 patients. The public CSTL 5 mm annotation archive provides series IDs, coordinates and diameter. It provides no date or interval field. Screening forecast metrics are pending a usable cohort.

One CMB-LCA axial CT pair had a verified 98-day DICOM interval, 100.0% coverage and 129.91 HU copy-forward error. This measured acquisition and registration feasibility in one cancer patient with unknown treatment.

The automatic masks on the two scans had 30.7% airway and 31.3% vessel centerline recall within 2 mm after rigid registration. These figures reflect a mixture of registration, scan acquisition, anatomy change and segmentation.

## Annual airway and vessel validation

The candidate retained 50% of the fine-grid boundary checkpoint's predicted CT change. It used only baseline CT information. The baseline centroid crop, 2 mm matching tolerance and the native follow-up automatic references followed the original scoring protocol. This is development validation.

8 of eight planned patients processed, 8 scored, 0 excluded.

| Metric | N | Blend | Boundary forecast | Current annual | Copy-forward | Stretch goal |
|---|---:|---:|---:|---:|---:|---:|
| airways recall | 8 | 40.7% | 29.9% | 11.5% | 41.3% | 75% |
| airways precision | 8 | 48.4% | 49.5% | 43.4% | 47.2% | 70% |
| airways dice | 8 | 45.9% | 45.0% | 32.4% | 45.8% | — |
| vessels recall | 8 | 42.2% | 33.7% | 19.7% | 44.1% | 70% |
| vessels precision | 8 | 44.7% | 43.1% | 40.0% | 44.5% | 70% |
| vessels dice | 8 | 50.7% | 48.8% | 36.2% | 50.3% | — |
| HU mae_hu | 8 | 92.82 | 89.40 | 88.91 | 102.52 | — |

Scored runtime 2919.5 seconds. Peak PyTorch allocation 2315 MiB.

The actual follow-up resampled to the fine grid provides an acquisition and segmentation control against the automatic native reference. Its lateral recall was airways 84.5% (8 patients), vessels 88.2% (8 patients).

Paired wins, losses and intervals are in the local aggregate JSON. Automatic anatomy masks limit interpretation. The forecast was compared in patches.

## Segmentation on recorded noncontrast CT

AirRC version 6 provides 254 masks and exact CT series identifiers, including 22 scans marked noncontrast. The publisher files passed their size and MD5 checks. Thirteen exact noncontrast CT matches fit the pilot download cap and avoided local series overlap. The smallest catalog match was 74,224,060 bytes. [Reference release](https://doi.org/10.6084/m9.figshare.26878867)

| Segmentation grid | Structure | Overall recall | Precision | Dice | Lateral recall | Lateral precision |
|---|---|---:|---:|---:|---:|---:|
| 1 mm label grid | airways | 87.4% | 95.1% | 92.6% | 87.1% | 94.7% |
| 1 mm label grid | vessels | 93.1% | 96.7% | 93.3% | 95.1% | 97.0% |
| Native | airways | 86.8% | 90.9% | 89.7% | 86.5% | 90.3% |
| Native | vessels | 90.8% | 93.2% | 88.5% | 94.3% | 93.4% |

One recorded CT, scored across valid coverage. Segmenter training overlap is unknown. The local overlay illustrates alignment and differences in the masks.

## Annual nodules

On seven common measurable cases, the fixed half-strength size-change estimate scored 0.830 mm versus 0.806 mm for zero growth, 0.820 mm for the annual model, 1.356 mm for the patch and 1.605 mm for the real-scan detector. Four wins and three losses versus zero growth. The paired mean gain was −0.024 mm and the descriptive interval included zero. The size-change target is at most 1.0 mm and at least 20% better than zero growth.

The annual new-lesion archive records 2/69 forecast matches, 2/69 for copy-forward, and 53/69 on actual scans. Stretch goal is 51% with a gain over copy-forward. The 14 later-visit reserve pairs and the 96-patient confirmation group were outside this run.

## Full-volume readiness and next actions

The annual demo uses cohort150.pt. The blend improved matched CT error versus copy-forward in all eight cases. Copy-forward recovered more vessel centerline points in every case. The blend did not pass the branch criterion for full-volume testing. The annual full-volume benchmark on 177 patients remains the relevant comparison for coverage, HU error and lung shape.

1. Check eligibility on a timed short-interval roster, especially treatment dates, reconstruction and label coverage.
2. Review local branch alignment, then test a forecast change designed to retain baseline anatomy without erasing local changes.
3. Add verified linked size measurements and adjudicated incident findings before independent confirmation.

Run from the repository root with the LungTwin environment. Use `python -m src.audit_short_ct_catalog`, `python -m src.validate_branch_blend`, `python -m src.validate_airrc`, `python -m src.validate_airrc --score`, and `python -m src.validate_growth_shrinkage`. Keep the local protocols, checkpoints and medical artifacts in the ignored directories.
