# LungTwin five-minute demo script

Run on Kai's PC in single-process mode (see [HANDOFF.md](HANDOFF.md)): `http://localhost:8000`.
Before the demo: import the `typical` and `failure` packages (see [STATUS-FOR-KAI.md](STATUS-FOR-KAI.md)), set
`LUNGTWIN_CHECKPOINT`, and confirm the header says "Model connected". Don't show the synthetic phantom
unless demonstrating the labeling safeguards.

| Time | Show | Say |
|---|---|---|
| 0:00–0:40 | Header and results table | The question: can a model forecast next year's screening CT from this year's? Research prototype, not clinical. |
| 0:40–1:30 | Headline + results table | 177 held-out patients. The bar is copy-forward. Whole-lung error 131.54 → 115.19 HU, lower in 176 of 177. Then read the honest rows: surface not better, nodule growth inconclusive, new lesions found 2 of 69 (same as copy-forward). |
| 1:30–2:40 | `typical` case → 3D + slices | Lung surfaces for earlier, forecast, actual; rotate one, all follow. Drag the cut plane through a landmark; the CT slice below is the same physical place. Surfaces show shape; findings are read in the CT. |
| 2:40–3:30 | CT slices → Run forecast | Live run on the GPU; badge shows checkpoint and time. Earlier CT stays visible meanwhile. |
| 3:30–4:20 | Overlays; Copy-forward | Change vs earlier (signed scale), then Forecast error (only inside follow-up coverage). Toggle Copy-forward and compare its error. |
| 4:20–4:40 | `failure` case | The weakest held-out result, shown on purpose. |
| 4:30–5:00 | Limits | Rigid alignment, heuristic lung mask, small cohort. Lesion preservation and clinical usefulness are unmeasured. |

Fallback if the model can't run live: use a case imported with `--forecast` (badge says "precomputed").
Never present the synthetic phantom's fixture as a prediction. It is labeled SYNTHETIC on screen.
