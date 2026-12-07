# Run LungTwin on a MacBook

Use the Mac for the viewer, packaged CT and 3D layers, and optional CPU forecast inference. Use the Windows RTX machine for training, live whole-lung nodule detection, and automatic airway and vessel segmentation. The current preview's detection and automatic segmentation paths are CUDA-specific.

If you are using Codex on the Mac, give it this file and ask it to check the machine, set up the environment, start the preview, and smoke-test a packaged case. The Windows files below must already be accessible to the Mac. Do not upload them to GitHub or chat.

## Transfer the working demo privately

The Windows preview may contain uncommitted app changes. Use the Windows source below to reproduce that preview. A clone of shared main alone gives you the committed app version.

| Windows source | Destination on the Mac |
| --- | --- |
| D:\LungTwin-import-preview\backend and frontend, plus its requirements.txt | ~/LungTwin/app/ |
| D:\LungTwin\src and configs | ~/LungTwin/ml/ |
| D:\LungTwin\models\cohort150.pt | ~/LungTwin/ml/models/cohort150.pt |
| D:\LungTwin\reports\nodule-first-demo\data\cases | ~/LungTwin/demo-data/cases/ |

Keep each case folder intact so its manifest can find its CT assets and meshes. The packaged annual-typical, verified-growth, and stable-control cases are enough for the first check. Skip .git, .venv, node_modules, caches, raw DICOMs, and training outputs when transferring the app folders. Use only authorized demo cases and a private transfer method.

## Build and launch

Check uname -m and sw_vers first. On Apple Silicon, start with native ARM64 Python 3.12 and Node.js 22. On an Intel Mac, verify that the installed macOS and Python versions have compatible PyTorch and SimpleITK wheels before proceeding. Use the normal macOS PyTorch package.

~~~bash
cd "$HOME/LungTwin/app"
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install torch -r requirements.txt -r backend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build

export LUNGTWIN_DATA_DIR="$HOME/LungTwin/demo-data"
export LUNGTWIN_ML_ROOT="$HOME/LungTwin/ml"
export LUNGTWIN_CHECKPOINT="$LUNGTWIN_ML_ROOT/models/cohort150.pt"
export LUNGTWIN_PYTHON="$HOME/LungTwin/app/.venv/bin/python"
export LUNGTWIN_DEVICE=cpu
export LUNGTWIN_MODEL_TIMEOUT=1800

python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8009
~~~

## Smoke test

1. Open http://127.0.0.1:8009/api/health. Check that the case count is positive and model.available is true for live forecasting. If the checkpoint is still pending, the packaged viewer can be checked first.
2. Open http://127.0.0.1:8009/ and load Typical. Confirm that CT navigation and the saved airway and vessel layers work.
3. If a CPU rehearsal is needed, run one forecast on Stable control using a copy of the demo data and time it. Keep the packaged forecast available for the presentation.

These steps were checked against the Windows setup and source. Mac installation and runtime need the smoke test above.
