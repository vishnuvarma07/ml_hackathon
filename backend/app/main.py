"""LungTwin demo API. Run: uvicorn app.main:app --port 8000 (from backend/)."""
import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .cases import CaseError, CaseStore, StaleRevision, read_points
from .config import REPO_ROOT, load_settings
from .model_adapter import ModelAdapter, ModelUnavailable, PredictionFailed
from .volumes import VolumeError, encode

DISCLAIMER = "Research prototype. Not for clinical use."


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

    @app.get("/api/cases/{case_id}")
    def case_detail(case_id: str, forecast: str | None = None):
        """forecast=live|precomputed picks which forecast fills the predicted slots (default: latest)."""
        return guarded(lambda: store.detail(case_id, forecast))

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
