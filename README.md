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
.\.venv\Scripts\python.exe -m src.train --config configs/pilot.json
.\.venv\Scripts\python.exe -m src.evaluate
~~~

Review preprocessing status and registration overlays before training. Six patients are enough to exercise the pipeline, with four train, one validation and one test case if all pass. Larger independent splits are required for meaningful performance estimates. Freeze the manifest before fitting. If QC rejects a case, retain its split and record the rejection. Never use test patients for selection or tuning.

The earlier CT defines geometry, model features and the lung mask. Rigid registration maps the later target onto that grid. Predictions and baseline are computed from the earlier scan alone. Scoring uses overlap with the later scan and reports equal-weight patient means for lung-mask MAE and full-overlap MAE in clipped HU. Registration can contribute to error or obscure change. The heuristic lung mask can miss disease, and visually similar slices cannot establish clinically meaningful change. Report the copy baseline alongside the model for every held-out evaluation.

See [data](data/README.md) and the [inference contract](reports/contract.md).

The [environment report](reports/environment.md) records the installed dependency versions and verification results.
