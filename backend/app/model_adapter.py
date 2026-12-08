"""The ONLY place that knows how Kai's model is invoked.

Current implementation wraps Kai's CLI from reports/contract.md:

    python -m src.model input.npz forecast.npz --checkpoint <ckpt> --device <dev>

Input NPZ: hu (float32 Z/Y/X), spacing_xyz, origin_xyz, direction_xyz (2 mm, LPS).
Output NPZ: same keys; hu is the forecast in HU clipped to [-1000, 400]. The output may
be the full earlier grid or an axis-aligned crop of it (origin must sit on a voxel).

After a valid forecast, the lung surface is extracted with Kai's own mesh CLI

    python -m src.mesh forecast.npz lung_surface.ply

so the 3D forecast view always comes from the same run as the CT. A surface failure never
fails the forecast; it is recorded and shown as "Live surface unavailable".

To connect a different model, change this file only. Everything else talks to
`ModelAdapter.status()` and `ModelAdapter.predict()`.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import threading
import time
import uuid

import numpy as np

from .config import Settings
from .volumes import Volume, VolumeError, read_npz


class ModelUnavailable(RuntimeError):
    """No usable trained model is connected."""


class PredictionFailed(RuntimeError):
    """The model ran but did not produce a valid forecast."""


@dataclass
class Prediction:
    volume: Volume
    provenance: dict
    job: Path                 # folder holding forecast.npz (and lung_surface.ply when surface ok)
    surface: dict             # {"status": "ok"|"unavailable", "reason"?, "seconds"?, ...}

SURFACE_SEGMENTATION = "Kai's src.mesh: lung_mask on the live forecast, marching cubes"


class ModelAdapter:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._torch_ok: bool | None = None

    def status(self) -> dict:
        ckpt = self.settings.checkpoint
        if ckpt is None:
            return {"available": False, "reason": "No checkpoint configured (set LUNGTWIN_CHECKPOINT)."}
        if not ckpt.is_file():
            return {"available": False, "reason": f"Checkpoint file not found: {ckpt.name}"}
        if not (self.settings.ml_repo_root / "src" / "model.py").is_file():
            return {"available": False, "reason": "Model code src/model.py not found (check LUNGTWIN_ML_ROOT)."}
        if not self._python_has_torch():
            return {"available": False,
                    "reason": "The model Python environment cannot import torch/scipy/SimpleITK/pydicom "
                              "(set LUNGTWIN_PYTHON to Kai's .venv python)."}
        return {"available": True, "checkpoint": ckpt.name, "device": self.settings.model_device,
                "busy": self._lock.locked()}

    def _python_has_torch(self) -> bool:
        if self._torch_ok is None:
            try:
                result = subprocess.run([self.settings.model_python, "-c", "import torch, scipy, SimpleITK, pydicom"],
                                        capture_output=True, timeout=60)
                self._torch_ok = result.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                self._torch_ok = False
        return self._torch_ok

    def predict(self, earlier: Volume, jobs_dir: Path) -> Prediction:
        status = self.status()
        if not status["available"]:
            raise ModelUnavailable(f"Model unavailable: {status['reason']}")
        if not self._lock.acquire(blocking=False):
            raise PredictionFailed("Another prediction is already running. Try again when it finishes.")
        job = jobs_dir / f"job-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        try:
            job.mkdir(parents=True)
            source, output = job / "input.npz", job / "forecast.npz"
            np.savez_compressed(source, hu=earlier.data.astype(np.float32),
                                spacing_xyz=np.asarray(earlier.spacing_xyz),
                                origin_xyz=np.asarray(earlier.origin_xyz),
                                direction_xyz=np.asarray(earlier.direction_xyz))
            ckpt = self.settings.checkpoint
            command = [self.settings.model_python, "-m", "src.model", str(source), str(output),
                       "--checkpoint", str(ckpt), "--device", self.settings.model_device]
            started = time.perf_counter()
            try:
                result = subprocess.run(command, cwd=self.settings.ml_repo_root, capture_output=True,
                                        text=True, timeout=self.settings.model_timeout_s)
            except subprocess.TimeoutExpired as error:
                raise PredictionFailed(
                    f"Model timed out after {self.settings.model_timeout_s:.0f} s") from error
            elapsed = time.perf_counter() - started
            (job / "model.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
            if result.returncode != 0 or not output.is_file():
                # Details stay in the job log; the API returns a generic message.
                raise PredictionFailed(f"Model process failed (exit {result.returncode}). See server job log.")
            try:
                forecast = read_npz(output, "hu")
            except VolumeError as error:
                raise PredictionFailed(f"Model output is invalid: {error}") from error
            provenance = {
                "source": "live_model",
                "checkpoint": ckpt.name,
                "checkpoint_sha256": _sha256(ckpt),
                "device": self.settings.model_device,
                "seconds": round(elapsed, 2),
                "job": job.name,
            }
            surface = self._surface(earlier, forecast, output, job)
            return Prediction(forecast, provenance, job, surface)
        except Exception:
            (job / "forecast.npz").unlink(missing_ok=True)   # never serve partial output
            raise
        finally:
            self._lock.release()


    def _surface(self, earlier: Volume, forecast: Volume, forecast_file: Path, job: Path) -> dict:
        """Runs Kai's mesh CLI on the forecast. Never raises; returns a status record."""
        if (forecast.data.shape != earlier.data.shape
                or not np.allclose(forecast.origin_xyz, earlier.origin_xyz, atol=1e-3)):
            return {"status": "unavailable", "reason":
                    "the forecast covers only part of the scan, so a lung surface from it would be cut open"}
        return self.extract_surface(forecast_file, job / "lung_surface.ply", SURFACE_SEGMENTATION)

    def extract_surface(self, volume_file: Path, target: Path, segmentation: str) -> dict:
        """Extract and validate a surface from the supplied CT file."""
        def unavailable(reason: str) -> dict:
            target.unlink(missing_ok=True)
            return {"status": "unavailable", "reason": reason}

        if not (self.settings.ml_repo_root / "src" / "mesh.py").is_file():
            return unavailable("Kai's surface code src/mesh.py was not found")
        command = [self.settings.model_python, "-m", "src.mesh", str(volume_file), str(target)]
        started = time.perf_counter()
        try:
            result = subprocess.run(command, cwd=self.settings.ml_repo_root, capture_output=True,
                                    text=True, timeout=self.settings.model_timeout_s)
        except (OSError, subprocess.TimeoutExpired):
            return unavailable("surface extraction did not finish in time")
        (target.parent / "mesh.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        if result.returncode != 0 or not target.is_file():
            return unavailable(f"surface extraction failed (exit {result.returncode}); see server job log")
        from .cases import MAX_MESH_BYTES, read_ply_header   # local import avoids a cycle
        try:
            if target.stat().st_size > MAX_MESH_BYTES:
                return unavailable("the extracted surface file is too large")
            info = read_ply_header(target)
        except (OSError, VolumeError) as error:
            return unavailable(f"the extracted surface is invalid: {error}")
        return {"status": "ok", "seconds": round(time.perf_counter() - started, 2),
                "segmentation": segmentation, **info}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
