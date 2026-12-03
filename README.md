# LungTwin

Research prototype for T0 → T1 screening CT forecasting. The model learns a 3D residual from scratch. Output is a complete volume on the earlier scan’s 2 mm grid, in clipped HU. Research use only.

## Windows setup

In PowerShell:

~~~powershell
winget install --id Python.Python.3.12 -e --scope user --accept-package-agreements --accept-source-agreements
winget install --id Git.Git -e --scope user --accept-package-agreements --accept-source-agreements
winget install --id GitHub.cli -e --accept-package-agreements --accept-source-agreements
Set-Location D:\LungTwin
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
nvidia-smi
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); assert (torch.arange(4, device='cuda')**2).sum().item()==14"
~~~

The RTX 3060 Ti has 8192 MiB VRAM. The NVIDIA 610.88 driver supports the CUDA 12.6 wheel. The first run uses 48³ patches, batch size 1, width 12, automatic mixed precision with gradient scaling, and deterministic PyTorch operations. The smoke test's peak allocation covers model training on synthetic inputs. Windows desktop load and real-case runtime can vary.

## Smoke and pilot

~~~powershell
.\.venv\Scripts\python.exe -m tests.smoke --device cuda --pilot-shape
.\.venv\Scripts\python.exe -m src.data plan --patients 6 --seed 42
# Review the estimated size printed above before running the downloader.
.\.venv\Scripts\python.exe -m src.data download --approve
.\.venv\Scripts\python.exe -m src.preprocess
.\.venv\Scripts\python.exe -m src.evaluate --baseline-only --output reports/pilot-baseline
.\.venv\Scripts\python.exe -m src.train --config configs/pilot.json
.\.venv\Scripts\python.exe -m src.evaluate
~~~

Review preprocessing status and registration overlays before training. Six patients are enough to exercise the pipeline, with four train, one validation and one test case if all pass. Larger independent splits are required for meaningful performance estimates. Freeze the manifest before fitting. If QC rejects a case, retain its split and record the rejection. Never use test patients for selection or tuning.

The earlier CT defines geometry, model features and the lung mask. Rigid registration maps the later target onto that grid. Predictions and baseline are computed from the earlier scan alone. Scoring uses overlap with the later scan and reports equal-weight patient means for lung-mask MAE and full-overlap MAE in clipped HU. Registration can contribute to error or obscure change. The heuristic lung mask can miss disease, and visually similar slices cannot establish clinically meaningful change. Report the copy baseline alongside the model for every held-out evaluation.

See [data](data/README.md) and the [inference contract](reports/contract.md).

The [environment report](reports/environment.md) records the installed dependency versions and verification results.

To extend the pilot, freeze a separate manifest and review the additional byte estimate before downloading:

~~~powershell
.\.venv\Scripts\python.exe -m src.data plan --patients 12 --seed 42 --extend-from data/manifests/pilot.json --manifest data/manifests/expanded.json
.\.venv\Scripts\python.exe -m src.data download --approve --manifest data/manifests/expanded.json
.\.venv\Scripts\python.exe -m src.preprocess --manifest data/manifests/expanded.json --qc-manifest data/manifests/expanded-processed.json
.\.venv\Scripts\python.exe -m src.evaluate --manifest data/manifests/expanded-processed.json --baseline-only --output reports/expanded-baseline
.\.venv\Scripts\python.exe -m src.train --config configs/pilot.json --manifest data/manifests/expanded-processed.json --checkpoint models/expanded.pt
.\.venv\Scripts\python.exe -m src.evaluate --manifest data/manifests/expanded-processed.json --checkpoint models/expanded.pt --output reports/expanded
~~~

Inspect the manifest and overlays before the baseline or training. Preprocessing writes all QC outcomes and exits nonzero if any pair fails. Training and evaluation read only ready patients from their designated split. The checkpoint is selected using fixed validation patches. The adjacent JSON records the configuration, manifest hash, validation history and CUDA training memory. The evaluation report records patient-level MAE and full-volume inference time and memory. Its comparison figures show absolute error on the same matched slice, with a cyan outline indicating the evaluation lung mask.

See the [real CT results](reports/pilot-results.md) for QC counts, the comparison with copying T0, and standalone inference timings.

## Larger-cohort run

Use a distinct local manifest and checkpoint to preserve the demo. The following commands assume the 24-patient metadata-only manifest exists. Review the catalog estimate before downloading.

~~~powershell
.\.venv\Scripts\python.exe -m src.data plan --patients 60 --max-gib 12 --seed 42 --extend-from data/manifests/next-cohort-metadata-only.json --manifest data/manifests/cohort60.json
.\.venv\Scripts\python.exe -m src.data download --approve --manifest data/manifests/cohort60.json --max-gib 12 --workers 4
.\.venv\Scripts\python.exe -m src.preprocess --manifest data/manifests/cohort60.json --qc-manifest data/manifests/cohort60-processed.json --reuse-qc data/manifests/expanded-processed.json --workers 3
.\.venv\Scripts\python.exe -m src.train --config configs/cohort60.json --manifest data/manifests/cohort60-processed.json --checkpoint models/cohort60.pt
.\.venv\Scripts\python.exe -m src.evaluate --manifest data/manifests/cohort60-processed.json --exclude-manifest data/manifests/expanded-processed.json --checkpoint models/cohort60.pt --output reports/cohort60 --geometry
~~~

For overlapping downloads and QC, launch preprocessing in a second shell with `--await-raw-seconds 1200`. Inspect the complete QC manifest before any training. A nonzero preprocessing exit can indicate that QC finished with rejected pairs. Review the failures and retain the original splits. The larger run uses memory-mapped training arrays and selects the best checkpoint on patient-averaged full-volume validation lung MAE. Geometry metrics compare heuristic masks over the common field of view and report the number of comparable cases.

The second expansion uses the same workflow with a new frozen manifest and `configs/cohort84.json`. The config initializes from `models/cohort60.pt`, runs 3,000 updates with a lower learning rate, and keeps the starting checkpoint when no later validation score improves. Use `--exclude-manifest data/manifests/cohort60-processed.json` for the fresh test comparison. Compare both checkpoints on these same patients before selecting a candidate for a new independent evaluation.

To expand to 150 matched patients, preserve the 84-patient split assignments and use a separate checkpoint:

~~~powershell
.\.venv\Scripts\python.exe -m src.data plan --patients 150 --max-gib 32 --seed 44 --extend-from data/manifests/cohort84.json --manifest data/manifests/cohort150.json
.\.venv\Scripts\python.exe -m src.data download --approve --manifest data/manifests/cohort150.json --max-gib 32 --workers 4
.\.venv\Scripts\python.exe -m src.preprocess --manifest data/manifests/cohort150.json --qc-manifest data/manifests/cohort150-processed.json --reuse-qc data/manifests/cohort84-processed.json --workers 3
.\.venv\Scripts\python.exe -m src.train --config configs/cohort150.json --manifest data/manifests/cohort150-processed.json --checkpoint models/cohort150.pt
.\.venv\Scripts\python.exe -m src.evaluate --manifest data/manifests/cohort150-processed.json --exclude-manifest data/manifests/cohort84-processed.json --checkpoint models/cohort150.pt --output reports/cohort150 --geometry
~~~

Score `models/cohort84.pt` on those same new test patients in a separate output directory. Keep the dataset files, forecasts, and checkpoints local.
