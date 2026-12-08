# Test the UI preview on a Mac

This branch contains the UI and API previously running in the Windows preview worktree. Use shared main for regular work. This branch is for review.

## Start with synthetic 3D data

Use native Python 3.12 and Node.js 22. From the root of this branch:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r backend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build

export LUNGTWIN_DATA_DIR="$PWD/demo_data"
export LUNGTWIN_DEVICE=cpu
python backend/scripts/make_synthetic_case.py
python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8009
~~~

Open http://127.0.0.1:8009/ and choose **3D + slices**. If the phantom is hidden, enable **Show reference and test cases** and select it. The synthetic case exercises CT navigation, lung shells, airway and vessel isolation, nodule markers, nodule surfaces, and the forecast missing-layer state. Its forecast slot contains an explicitly labeled synthetic test crop.

## Load the real demo

Copy the private packaged case folders into demo_data/cases, keeping each manifest with its CT and mesh assets. This branch replaces the need to copy the Windows app source described in [the original Mac setup guide](MACBOOK-SETUP.md). On the real cases, try these checks:

- **Typical** — inspect the baseline and packaged forecast, isolate the airway and vessel layers individually, and check linked rotation and clipping.
- **Verified growth** and **Stable control** — jump to baseline and actual nodule markers in every plane. These cases have no forecast nodule surface.
- **RIDER contour reference** — isolate the contour-backed nodule surface on each measured scan. This is a same-day reference case.

The packaged cases and assets stay private and out of Git. A checkpoint is optional for watching the saved demo. To try a live CPU forecast, install the macOS PyTorch package, set LUNGTWIN_CHECKPOINT to the private cohort150.pt path, and restart the server. Set LUNGTWIN_ML_ROOT if you use a separate ML checkout. Current automatic airway/vessel generation and the whole-lung detector require CUDA, so generate those layers on Windows and use packaged results on Mac.

## Windows validation for this branch

- Production frontend build passed. All nine frontend marker geometry tests and 20 backend tests passed.
- All eight local packages were checked through the API. All 35 volume routes and 43 advertised layer routes returned data.
- A live CUDA forecast on an isolated Stable control copy returned successfully in about 9 seconds. Its CT and lung shell were served under the same revision. The packaged forecast remained available.
- Chrome rendered the synthetic 3D and slice preview. The screenshot below uses only the generated phantom.

![Synthetic LungTwin 3D viewer](ui-preview-synthetic.png)

## Comparison and point-prompted contours

Choose **Copy-forward vs. forecast** on a case with an actual follow-up. The two error overlays use the same follow-up, coverage, and HU scale. The per-case metrics describe the packaged forecast.

In **3D + slices**, click a nodule marker or surface to move the linked CT slices to that location. **Findings** also provides keyboard-accessible jump controls.

For experimental no-file baseline contouring, set LUNGTWIN_NODULE_MODELS to a private directory containing the five trusted caliper-supervised_span-fold1.local.pt through caliper-supervised_span-fold5.local.pt checkpoints. Install PyTorch in the backend environment and restart the server. This contour inference runs on CPU. In **Findings**, select a baseline or AI candidate point and choose **Generate baseline contour**. The single generated surface is shown under **Nodule surface**. Existing reference or uploaded contours are protected. An unusable crop returns an explanation. Forecast contour generation still requires separate validation.
