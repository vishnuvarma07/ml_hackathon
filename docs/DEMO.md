# LungTwin five-minute demo script

Run on Kai's PC in single-process mode (see [HANDOFF.md](HANDOFF.md)): `http://localhost:8000`.
Before the demo: import 2–3 held-out cases, set `LUNGTWIN_CHECKPOINT`, and confirm the header says
"Model connected". Close the synthetic phantom unless showing the labeling safeguards.

| Time | Show | Say |
|---|---|---|
| 0:00–0:40 | Header and results table | The question: can a model forecast next year's screening CT from this year's? Research prototype, not clinical. |
| 0:40–1:40 | Held-out results table | 12 held-out patients the model never saw. The bar to beat is "copy the earlier scan". Lung MAE 86.61 → 74.30 HU; lower than copy on all 12 patients. Surface distance is tied, so we don't claim better boundaries. |
| 1:40–3:00 | Pick a held-out case → Run model | Earlier input, predicted follow-up, actual follow-up, on one synchronized crosshair across all three planes. Note the badge: checkpoint and run time on the GPU. |
| 3:00–3:45 | Middle column → Copy-earlier baseline; toggle Change vs earlier | The baseline is labeled "not a prediction". The overlay shows where scans differ from the earlier one; it's a viewing aid, not a metric. |
| 3:45–4:30 | Hatching; Lung mask outline | Hatched regions have no data (outside a crop or the follow-up's field of view). They are never shown as air. |
| 4:30–5:00 | Limits | Rigid alignment, heuristic lung mask, small cohort. Lesion preservation and clinical usefulness are unmeasured. |

Fallback if the model can't run live: use a case imported with `--forecast` (badge says "precomputed").
Never present the synthetic phantom's fixture as a prediction. It is labeled SYNTHETIC on screen.
