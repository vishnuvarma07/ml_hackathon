"""LungTwin demo API. Run: uvicorn app.main:app --port 8000 (from backend/)."""
from hashlib import sha256
import asyncio
import json
import os
import subprocess
from threading import Lock
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

from starlette.concurrency import run_in_threadpool

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .cases import CaseError, CaseStore, StaleRevision, read_points
from .config import REPO_ROOT, load_settings
from .model_adapter import ModelAdapter, ModelUnavailable, PredictionFailed
from .prepared_import import MAX_UPLOAD, publish_import
from .nodule_import import publish_contour, write_imported_contour
from .nodule_auto import available as auto_contour_available, segment_point
from .volumes import GEOMETRY_KEYS
from pydantic import BaseModel, FiniteFloat
from .volumes import VolumeError, encode

DISCLAIMER = "Research prototype. Not for clinical use."


class ContourPrompt(BaseModel):
    point: tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def create_app(settings=None) -> FastAPI:
    settings = settings or load_settings()
    store = CaseStore(settings.data_dir)
    adapter = ModelAdapter(settings)
    app = FastAPI(title="LungTwin demo API", version="1")
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.state.settings, app.state.store, app.state.adapter = settings, store, adapter

    @app.exception_handler(ApiError)
    async def api_error(_: Request, error: ApiError):
        return JSONResponse({"error": {"code": error.code, "message": error.message}}, error.status)

    def guarded(call):
        try:
            return call()
        except CaseError as error:
            raise ApiError(404, "not_found", str(error)) from error
        except StaleRevision as error:
            raise ApiError(409, "stale_revision", str(error)) from error
        except VolumeError as error:
            raise ApiError(422, "volume_error", str(error)) from error

    @app.get("/api/health")
    def health():
        return {"status": "ok", "disclaimer": DISCLAIMER, "cases": len(store.ids()),
                "model": adapter.status()}

    @app.get("/api/model")
    def model_status():
        return adapter.status()

    @app.get("/api/cases")
    def list_cases():
        cases = []
        for case_id in store.ids():
            try:
                cases.append(store.summary(case_id))
            except CaseError as error:
                cases.append({"case_id": case_id, "label": case_id, "error": str(error)})
        return {"cases": cases, "disclaimer": DISCLAIMER}

    import_lock = asyncio.Lock()
    branch_lock = Lock()
    queue_lock = asyncio.Lock()
    branch_jobs: dict[str, asyncio.Task] = {}
    branch_status: dict[str, str] = {}

    def queue_baseline(case_id: str):
        if case_id in branch_jobs:
            return
        # The development test fixtures and CPU-only previews need no GPU job.
        if settings.model_device != "cuda" or not (settings.ml_repo_root / "models/totalsegmentator").is_dir():
            return
        branch_status[case_id] = "queued"

        async def worker():
            try:
                async with queue_lock:
                    branch_status[case_id] = "running"
                    await run_in_threadpool(build_anatomy, case_id, "earlier", None, True)
                branch_status.pop(case_id, None)
            except Exception:
                branch_status[case_id] = "failed"
            finally:
                branch_jobs.pop(case_id, None)

        branch_jobs[case_id] = asyncio.create_task(worker())

    @app.post("/api/cases/import", status_code=201)
    async def import_case(request: Request):
        if request.headers.get("content-type") != "application/octet-stream":
            raise ApiError(415, "import_type", "Choose a prepared .npz file.")
        length = request.headers.get("content-length")
        if length is not None and (not length.isdecimal() or int(length) > MAX_UPLOAD):
            raise ApiError(413, "import_size", "Prepared NPZ files must be 128 MiB or smaller.")
        label = unquote(request.headers.get("x-case-label", "")).strip() or "Imported baseline CT"
        if len(label) > 80 or any(not char.isprintable() for char in label):
            raise ApiError(422, "import_label", "Use a printable display name of up to 80 characters.")
        if import_lock.locked():
            raise ApiError(409, "import_busy", "Another scan is importing. Try again when it finishes.")
        async with import_lock:
            settings.data_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".upload-", dir=settings.data_dir) as temp:
                path = Path(temp) / "upload.npz"
                received = 0
                with path.open("wb") as target:
                    async for chunk in request.stream():
                        received += len(chunk)
                        if received > MAX_UPLOAD:
                            raise ApiError(413, "import_size", "Prepared NPZ files must be 128 MiB or smaller.")
                        target.write(chunk)
                imported = await run_in_threadpool(guarded, lambda: publish_import(settings.data_dir, path, label, adapter))
            queue_baseline(imported["case_id"])
            return imported

    @app.get("/api/cases/{case_id}")
    def case_detail(case_id: str, forecast: str | None = None):
        """forecast=live|precomputed picks which forecast fills the predicted slots (default: latest)."""
        detail = guarded(lambda: store.detail(case_id, forecast))
        model_dir = os.environ.get("LUNGTWIN_NODULE_MODELS")
        detail["auto_contour_available"] = auto_contour_available(Path(model_dir) if model_dir else None)
        detail["baseline_branches"] = branch_status.get(case_id)
        record = store.directory(case_id) / "candidate-run.local.json"
        if record.is_file():
            data = json.loads(record.read_text(encoding="utf-8"))
            detail["candidate_search"] = {"count": len(data["candidates"]), "revision": str(record.stat().st_mtime_ns)}
        return detail

    @app.get("/api/cases/{case_id}/volumes/{kind}")
    def volume_bytes(case_id: str, kind: str, forecast: str | None = None, revision: str | None = None):
        volume, meta = guarded(lambda: store.volume(case_id, kind, forecast, revision))
        body, dtype = encode(volume)
        headers = {"X-Volume-Meta": json.dumps({**meta, "dtype": dtype}, separators=(",", ":")),
                   "Cache-Control": "no-store"}
        return Response(body, media_type="application/octet-stream", headers=headers)

    @app.get("/api/cases/{case_id}/meshes/{kind}")
    def mesh_bytes(case_id: str, kind: str):
        file, meta = guarded(lambda: store.mesh(case_id, kind))
        return FileResponse(file, media_type="application/octet-stream",
                            headers={"X-Mesh-Meta": json.dumps(meta, separators=(",", ":")),
                                     "Cache-Control": "no-store"})

    @app.get("/api/cases/{case_id}/meshes/{kind}/{layer}")
    def layer_asset(case_id: str, kind: str, layer: str, forecast: str | None = None,
                    revision: str | None = None):
        file, meta = guarded(lambda: store.layer(case_id, kind, layer, forecast, revision))
        headers = {"X-Mesh-Meta": json.dumps(meta, separators=(",", ":")), "Cache-Control": "no-store"}
        if meta["geometry"] == "points":
            return JSONResponse({**meta, "points": read_points(file)}, headers=headers)
        return FileResponse(file, media_type="application/octet-stream", headers=headers)

    @app.post("/api/cases/{case_id}/predict")
    def predict(case_id: str):
        manifest = guarded(lambda: store.manifest(case_id))
        earlier, _ = guarded(lambda: store.volume(case_id, "earlier"))
        try:
            with branch_lock:
                result = adapter.predict(earlier, settings.data_dir / "jobs")
        except ModelUnavailable as error:
            raise ApiError(503, "model_unavailable", str(error)) from error
        except PredictionFailed as error:
            raise ApiError(500, "prediction_failed", str(error)) from error
        provenance = {**result.provenance, "input_synthetic": bool(manifest.get("synthetic"))}
        # The run folder is completed first, then the "latest" pointer is swapped atomically.
        # If inference failed above, nothing was published and the previous view stays valid.
        revision = store.publish_run(case_id, result.job, provenance, result.surface)
        _, meta = guarded(lambda: store.volume(case_id, "predicted", "live", revision))
        surface = {k: v for k, v in result.surface.items() if k != "segmentation"}
        return {"status": "complete", "revision": revision, "volume": meta, "surface": surface}

    @app.post("/api/cases/{case_id}/anatomy/{role}")
    def request_anatomy(case_id: str, role: str, revision: str | None = None):
        result = build_anatomy(case_id, role, revision)
        if role == "earlier":
            branch_status.pop(case_id, None)
        return result

    def build_anatomy(case_id: str, role: str, revision: str | None, wait=False):
        manifest = guarded(lambda: store.manifest(case_id))
        if not manifest.get("imported") or role not in {"earlier", "predicted"}:
            raise ApiError(422, "anatomy_scope", "Build branches is available on imported baseline and live forecast CTs.")
        folder = store.directory(case_id)
        ct = folder / "earlier.npz"
        if role == "predicted":
            live = guarded(lambda: store.live_run(case_id))
            if not live or not revision or live["revision"] != revision:
                raise ApiError(409, "stale_revision", "Select the current live forecast before building branches.")
            ct = live["volume_file"]
            folder = ct.parent
        if not branch_lock.acquire(blocking=wait):
            raise ApiError(409, "anatomy_busy", "Another anatomy job is running. Try again when it finishes.")
        try:
            output = folder / "internal-anatomy"
            record = output / "layers.json"
            _, layers, _ = guarded(lambda: store.generated_layers(case_id, role, "live" if role == "predicted" else None, revision))
            if not any(key in layers for key in ("airways", "pulmonary_vessels")):
                script = REPO_ROOT / "backend" / "scripts" / "segment_imported_anatomy.py"
                env = {**os.environ, "PYTHONPATH": str(settings.ml_repo_root),
                       "TOTALSEG_HOME_DIR": str(settings.ml_repo_root / "models" / "totalsegmentator"),
                       "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
                       "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "4"}
                try:
                    output.mkdir(parents=True, exist_ok=True)
                    with (output / "segment.local.log").open("wb") as log:
                        job = subprocess.run([settings.model_python, str(script), str(ct), str(output)],
                                             cwd=settings.ml_repo_root, env=env, timeout=settings.model_timeout_s,
                                             stdout=log, stderr=subprocess.STDOUT)
                except (OSError, subprocess.TimeoutExpired) as error:
                    raise ApiError(503, "anatomy_failed", "Branch segmentation could not finish. The CT is still available.") from error
                if job.returncode or not record.is_file():
                    raise ApiError(503, "anatomy_failed", "Branch segmentation failed. The CT is still available.")
            return {"status": "complete", "role": role, "revision": revision}
        finally:
            branch_lock.release()

    @app.post("/api/cases/{case_id}/auto-nodule-contour")
    def auto_contour(case_id: str, prompt: ContourPrompt):
        model_dir = os.environ.get("LUNGTWIN_NODULE_MODELS")
        if not model_dir or not auto_contour_available(Path(model_dir)):
            raise ApiError(503, "contour_unavailable", "Experimental contour weights are unavailable.")
        manifest = guarded(lambda: store.manifest(case_id))
        folder = store.directory(case_id)
        existing = guarded(lambda: store.detail(case_id))["layers"].get("earlier", {}).get("nodule_surface")
        if existing and not existing.get("provenance", {}).get("segmentation", "").startswith("Experimental point-prompted"):
            raise ApiError(409, "contour_exists", "This baseline already has a reference or uploaded nodule contour.")
        spec = manifest["volumes"]["earlier"]
        ct = (folder / spec["file"]).resolve()
        if folder.resolve() not in ct.parents:
            raise ApiError(422, "contour_ct", "Invalid baseline CT path.")
        if not branch_lock.acquire(blocking=False):
            raise ApiError(409, "anatomy_busy", "Another anatomy job is running. Try again when it finishes.")
        try:
            mask, volume = segment_point(ct, spec.get("key", "hu"), prompt.point, Path(model_dir))
            publish_contour(folder, sha256(ct.read_bytes()).hexdigest(), mask,
                            {key: getattr(volume, key) for key in GEOMETRY_KEYS},
                            "Experimental point-prompted contour on baseline CT")
        except VolumeError as error:
            raise ApiError(422, "contour_unusable", str(error)) from error
        finally:
            branch_lock.release()
        return {"status": "complete"}

    @app.post("/api/cases/{case_id}/nodule-contour/{role}")
    async def attach_contour(case_id: str, role: str, request: Request, revision: str | None = None):
        manifest = guarded(lambda: store.manifest(case_id))
        if not manifest.get("imported") or role not in {"earlier", "predicted"}:
            raise ApiError(422, "contour_scope", "Contours can be attached to imported baselines or their current live forecast.")
        folder = store.directory(case_id)
        ct = folder / "earlier.npz"
        if role == "predicted":
            live = guarded(lambda: store.live_run(case_id))
            if not live or not revision or live["revision"] != revision:
                raise ApiError(409, "stale_revision", "Select the current live forecast before attaching a contour.")
            ct = live["volume_file"]
            folder = ct.parent
        if request.headers.get("content-type") != "application/octet-stream":
            raise ApiError(415, "contour_type", "Choose a prepared nodule contour NPZ.")
        limit = 16 * 1024 * 1024
        if not branch_lock.acquire(blocking=False):
            raise ApiError(409, "anatomy_busy", "Another anatomy job is running. Try again when it finishes.")
        try:
            with TemporaryDirectory(prefix=".contour-", dir=settings.data_dir) as temp:
                contour = Path(temp) / "contour.npz"
                received = 0
                with contour.open("wb") as target:
                    async for chunk in request.stream():
                        received += len(chunk)
                        if received > limit:
                            raise ApiError(413, "contour_size", "Contour NPZ files must be 16 MiB or smaller.")
                        target.write(chunk)
                try:
                    await run_in_threadpool(write_imported_contour, folder, ct, contour, role)
                except VolumeError as error:
                    raise ApiError(422, "contour_invalid", str(error)) from error
            return {"status": "complete", "role": role, "revision": revision}
        finally:
            branch_lock.release()

    @app.post("/api/cases/{case_id}/detect-nodules")
    def detect_nodules(case_id: str):
        manifest = guarded(lambda: store.manifest(case_id))
        if manifest.get("synthetic"):
            raise ApiError(422, "detector_scope", "Choose a real baseline CT.")
        directory = store.directory(case_id)
        earlier, _ = guarded(lambda: store.volume(case_id, "earlier"))
        if not branch_lock.acquire(blocking=False):
            raise ApiError(409, "detector_busy", "A GPU job is running. Try again when it finishes.")
        try:
            with TemporaryDirectory(prefix=".detect-", dir=settings.data_dir) as temp:
                from .volumes import write_npz
                input_file = Path(temp) / "earlier.npz"
                output = Path(temp) / "candidates.json"
                write_npz(input_file, earlier)
                env = {**os.environ, "PYTHONPATH": str(settings.ml_repo_root)}
                script = REPO_ROOT / "backend/scripts/detect_whole_lung.py"
                try:
                    with (directory / "detector.local.log").open("wb") as log:
                        run = subprocess.run([settings.model_python, str(script), str(input_file), str(output)],
                                             cwd=settings.ml_repo_root, env=env, timeout=settings.model_timeout_s,
                                             stdout=log, stderr=subprocess.STDOUT)
                    if run.returncode or not output.is_file():
                        raise ValueError("detector failed")
                    data = json.loads(output.read_text(encoding="utf-8"))
                except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                    raise ApiError(503, "detector_failed", "The baseline search did not complete. The CT remains available.") from error
                candidates = data["candidates"]
                if len(candidates) > 500:
                    raise ApiError(422, "detector_limit", "Too many candidates for the viewer. No partial result was published.")
                target = directory / "candidate-points.local.json"
                points = [{"xyz_mm": c["xyz_mm"], "finding_id": f"AI-{i:03d}",
                           "label": f"AI candidate {i} · detector score {c['score']:.2f}"}
                          for i, c in enumerate(candidates, 1)]
                if points:
                    staged = Path(temp) / "points.json"
                    staged.write_text(json.dumps({"coordinate_frame": "LPS_mm", "points": points}), encoding="utf-8")
                    guarded(lambda: read_points(staged))
                    staged.replace(target)
                else:
                    target.unlink(missing_ok=True)
                output.replace(directory / "candidate-run.local.json")
                return {"status": "complete", "count": len(points)}
        finally:
            branch_lock.release()

    @app.get("/api/metrics")
    def cohort_metrics():
        path = settings.data_dir / "metrics" / "cohort.json"
        if not path.is_file():
            return {"available": False, "message": "No measured cohort metrics have been imported."}
        return {"available": True, **json.loads(path.read_text(encoding="utf-8"))}

    @app.get("/api/results")
    def reported_results():
        """Held-out results Kai measured, as written in his committed report (never computed here)."""
        reported = json.loads((Path(__file__).parent / "reported_results.json").read_text(encoding="utf-8"))
        reported.pop("_comment", None)
        report = REPO_ROOT / reported["source"]
        text = report.read_text(encoding="utf-8") if report.is_file() else ""
        checked = ("count", "copy", "model", "other", "detail")
        values = [row[k] for row in reported["rows"] for k in checked if row.get(k)] + reported["notes"]
        reported["verified_against_report"] = bool(text) and all(v in text for v in values)
        imported = settings.data_dir / "metrics" / "cohort.json"
        return {"reported": reported,
                "imported": json.loads(imported.read_text(encoding="utf-8")) if imported.is_file() else None}

    # Single-process demo: serve the built frontend (npm run build) if present.
    dist = REPO_ROOT / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")

    return app


app = create_app()
