# Noncontrast airway and vessel reference pilot

The AirRC v6 release provides 254 LUNA16 mask sets with CT series identifiers under CC BY 4.0. The publisher metadata marks 22 cases as noncontrast. We verified 13 exact public CT matches within a 160 MB transfer cap and chose the smallest before scoring. The baseline series was approximately 74 MB. Its native spacing was 0.762 × 0.762 × 2.5 mm. The reference provided a 1 mm isotropic label grid. [AirRC release](https://doi.org/10.6084/m9.figshare.26878867) · [Data descriptor](https://www.nature.com/articles/s41597-025-06074-6)

Both tests used TotalSegmentator and scored on the same reference grid and valid coverage. The native control segmented before resampling the masks. The other method resampled the CT to the reference grid before segmenting. Centerline matches used a 2 mm tolerance. Lateral points were at least 35 mm from the CT grid center along the left–right axis.

| Grid used for segmentation | Structure | Overall recall | Overall precision | Dice | Lateral recall | Lateral precision |
|---|---|---:|---:|---:|---:|---:|
| Native | Airway | 86.8% | 90.9% | 89.7% | 86.5% | 90.3% |
| 1 mm | Airway | 87.4% | 95.1% | 92.6% | 87.1% | 94.7% |
| Native | Combined pulmonary vessels | 90.8% | 93.2% | 88.5% | 94.3% | 93.4% |
| 1 mm | Combined pulmonary vessels | 93.1% | 96.7% | 93.3% | 95.1% | 97.0% |

The overlay was reviewed for alignment. This was one acquired CT and segmenter training overlap is unverified. Comparisons with AeroPath also differ in reference definitions and scan selection.

Reproduce with `python -m src.validate_airrc`, then `python -m src.validate_airrc --score` and `python -m src.validate_airrc --score --native`. Place the eight MD5-verified v6 label parts and metadata spreadsheet under the ignored AirRC raw directory before running.
