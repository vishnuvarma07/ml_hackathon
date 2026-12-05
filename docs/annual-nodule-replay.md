# Annual nodule measurement replay

The fixed numeric estimator retains 50% of the diameter change measured by the frozen patch forecast detector. We replayed it on an existing development set, disjoint from the four cases in the preceding pilot. Seven of eight eligible cases had measurements for every method.

| Method | Size-change MAE |
|---|---:|
| Zero growth | 0.806 mm |
| Current annual CT checkpoint | 0.820 mm |
| Half-strength numeric estimate | 0.830 mm |
| Patch CT forecast | 1.356 mm |
| Detector on recorded scan pairs | 1.605 mm |

The half-strength estimate beat zero growth on four of seven cases, with three losses. Its mean paired gain was −0.024 mm, with a descriptive bootstrap interval of −0.248 to +0.159 mm. The forecast patch and recorded follow-up each had eight detections and measurements among eight eligible cases. The annual model had seven detections, seven measurements, and one miss. Eleven of 19 linked cases failed the archived alignment or coverage checks. The numeric adjustment reduced patch error and kept the same detection coverage. It produced no CT output.

The archived annual incident benchmark on 55 patients measured 2 of 69 matches for copy-forward, 2 of 69 for the forecast, and 53 of 69 for actual follow-up with the same detector. Sixteen reference findings were missed even on actual follow-up. References were insufficient to adjudicate unmatched detections across whole scans. The 14 later-visit reserve pairs were outside this replay.

Run `python -m src.validate_growth_shrinkage` with the existing local development measurement report. The aggregate output can be shared. The protocol and patient-level results stay in the ignored reports directory.
