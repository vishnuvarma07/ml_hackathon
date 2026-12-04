# LungTwin ML experiment status

Use cohort150 as the full-volume demo checkpoint. The CLI and its output geometry are documented in the integration contract. The 1 mm research checkpoint forecasts a local patch centered on a known baseline nodule.

| Endpoint | Result |
|---|---|
| Whole-lung annual CT error | 115.19 HU for cohort150 versus 131.54 HU for copy-forward on 177 patients. Cohort150 had lower error in 176 patients. |
| Lung surface | Mean surface distance 2.920 mm for cohort150 and 2.887 mm for copy-forward on 176 comparable patients. The experimental boundary blend scored 2.902 mm and preserved a 12.10% whole-lung error reduction. It missed the surface target. |
| Existing nodule regions | On 89 patients in the independent confirmation cohort, the frozen 1 mm patch scored 120.55 HU versus 126.49 HU for cohort150 and 125.06 HU for copy-forward. |
| Nodule growth | On 56 measurable comparisons the 1 mm patch had 1.327 mm size-change error versus 1.375 mm for zero growth. The paired interval included zero. In the later seven-patient common development subset, zero growth had the lowest error. |
| New lesion visibility | The localized detector matched 2 of 69 labeled points for both cohort150 and copy-forward, and 53 of 69 on actual follow-up. Regional HU error improved by 4.05%, below the 5% target. |

Lung surface metrics use automatic masks on an aligned 2 mm grid. The development surface fine-tunes did not improve the current checkpoint's mean surface distance. The outer lung surface and registered CT slices support the research demo. Size changes and new lesions should be presented as evaluation outcomes with their denominators.

### Local experiment entry points

Run from the repository root with the environment in the setup documentation. Use `python -m src.target_cycle --smoke` to verify the surface evaluator against the archived benchmark before running it without the flag. Use `python -m src.target_training_loop --audit-only` for a metadata audit or omit the flag for the development loop. These experiment entry points expect their historical manifests, checkpoints and result files to be present in the local data and report directories.

Optional evaluation dependencies used in the local environment were openpyxl 3.1.5, MONAI 1.6.2, torchvision 0.27.1+cu126, pylibjpeg 2.1.0, and pylibjpeg-libjpeg 2.5.0. The nodule detector uses the official [MONAI RetinaNet bundle version 0.6.9](https://huggingface.co/MONAI/lung_nodule_ct_detection/tree/0.6.9), verified by SHA-256 before loading. Public annotation sources include [NLSTx](https://github.com/benVZ/NLSTx) and [TCIA New-lesion-LongCT](https://doi.org/10.7937/eyvh-ag54). Patient-level manifests, CT volumes, meshes, metrics, model weights and checkpoints are stored locally.
