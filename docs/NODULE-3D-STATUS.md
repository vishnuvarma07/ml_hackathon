# 3D nodule shaping status

## What the viewer can show today

LungTwin compares a baseline CT with a 12-month generated CT and, when available, an actual follow-up. The central question is whether an existing nodule's shape and size change. The lung shell, airways, and vessels provide anatomical context.

| Package | Verified availability | Demo use |
| --- | --- | --- |
| Typical | Baseline, forecast, and actual CT. All nine packaged 3D assets served successfully, covering the lung shell, airways, and vessels for each scan role. | Start here for the CT and layered 3D walkthrough. |
| Verified growth | Baseline, forecast, and actual CT. Lung shells plus baseline and actual nodule markers. | Jump to the observed nodule and compare the CTs. The package has no forecast nodule surface. |
| Stable control | Same scan roles and marker availability as Verified growth. | Show a stable comparison and exercise the marker jumps. The package has no forecast nodule surface. |
| RIDER contour reference | Real, contour-backed nodule surface and point marker served for each same-day scan. No forecast is packaged. | Show how a segmented nodule looks as an inspectable 3D layer. Label this as a real-scan reference example. |

All 20 backend tests passed in the current Windows preview. A read-only exercise of its real case packages returned HTTP 200 for the listed layers. This pass verified API delivery. Browser interactions, Mac runtime, and a fresh live run still need a rehearsal on the demo machine. The reviewed Windows preview includes local app edits, so check which revision is running when comparing behavior.

## What the contour experiment measured

The experimental contour model takes a small CT crop around a supplied point and predicts a 3D voxel mask. Its axial-span training loss adds explicit size supervision. Development used 16 exact-series, reader-contoured nodules on five previously inspected CTs with patient-disjoint folds. Those reference nodules were 3.52–8.44 mm. The detector supplied usable locations for nine targets. Dice measures overlap between the candidate mask and the reference mask.

| Comparison | Before axial-span loss | With axial-span loss |
| --- | ---: | ---: |
| Detector-seeded lesions measurable | 9/9 | 9/9 |
| Detector-seeded mean 3D Dice | 0.489 | 0.492 |
| Detector-seeded axial-span MAE | 1.333 mm | 1.111 mm |

The patient-averaged axial-span improvement was 0.375 mm across four contributing patients, with two wins and two ties. The exploratory paired bootstrap interval was 0.000–0.750 mm. At published reader centers the new model measured 16/16 and had mean Dice 0.681. The reader-center result assumes a location is already known. These are development measurements, with no promotion to the demo checkpoint.

Whole-lung detection is a separate stage. The frozen detector matched 9/16 reference findings on those scans. A combined proposal variant matched 11/16 and added 48 unmatched candidates. The unmatched candidates had no adjudicated labels. They do not support a false-positive rate or a claim that the detector finds all nodules.

## Repeatability and real change

Seven previously inspected same-day RIDER pairs were measured from automatically detected points. The points were proposed by independent whole-scan inference. Verified references were used afterward to associate the correct candidate for scoring. The diameter metric here is the longest axial span on the native slice of largest predicted mask area.

| Span-loss contour inference | Pairs measured | Apparent axial change ≥2 mm | Median absolute apparent 3D volume change | Largest apparent 3D volume change |
| --- | ---: | ---: | ---: | ---: |
| Single prompt | 7/7 | 0/7 | 20.2% | 60.7% |
| Averaged shifted prompts | 7/7 | 0/7 | 20.4% | 71.5% |

Volume change is the absolute relative difference in the two predicted mask volumes, using the earlier mask volume as the denominator. The same-day study measures repeatability. The results do not establish volume accuracy or annual change performance. With zero events in seven pairs, the Wilson 95% upper bound for apparent changes of at least 2 mm is about 35%. A stable axial span can therefore coexist with substantial variation in the 3D mask.

The previously inspected annual development check contained four linked pairs, with one grower, three stable nodules, and zero shrinkers. It supplied the published center separately on each real scan. The new contour measured all four, with 1.050 mm change MAE against published axial box spans, versus 1.473 mm for zero change and 0.912 mm for the frozen detector box. It missed the only grower. Its span stayed at 5.78 mm while the published box span went from 19.51 to 21.68 mm. The discrepancy persisted on adjacent slices. The scans did not have verified paired reader contours, so the box comparison cannot establish the true 3D boundary. On that case SAM measured +1.45 mm and graph cut abstained at follow-up. A separate larger-lesion LIDC check produced a 4 mm contour span against reader spans of 25–29 mm, even after widening the input crop.

## Viewer behavior and next acceptance check

- Keep nodule markers and **Jump to nodule** as the location controls. Show a distinct **Nodule surface** layer only when a verified contour or qualifying segmentation exists for that scan role. Keep the scan role and contour source visible.
- Keep baseline reference, actual follow-up, and generated forecast layers attributable to their respective CTs. For an unavailable forecast surface, display **No reliable forecast contour** and keep slices and other layers usable.
- Use Typical for the main anatomy and forecast walkthrough. Use Verified growth for the observed-change comparison and RIDER for the contour-backed 3D example. Leave predicted volume change out of the demo.
- For a future model comparison, freeze the scorer and select independently linked annual growers, shrinkers, and stable controls. Include larger and attached lesions. Require matching patient, visit, series, and same-lesion identity, with paired contours for volume accuracy. Compare against copy-forward or zero change on the same eligible cases. Report misses and abstentions, paired coverage, signed change error, and per-group direction. Require repeatability and independent real-change results before promoting a forecast nodule surface or change metric.

Local reproduction records are under reports/detector-30min and reports/demo-next-check. Those directories contain private artifacts and remain local. This document contains aggregate results only.
