"""The ONLY place that knows how Kai's model is invoked.

Current implementation wraps Kai's CLI from reports/contract.md:

    python -m src.model input.npz forecast.npz --checkpoint <ckpt> --device <dev>

Input NPZ: hu (float32 Z/Y/X), spacing_xyz, origin_xyz, direction_xyz (2 mm, LPS).
Output NPZ: same keys; hu is the forecast in HU clipped to [-1000, 400]. The output may
be the full earlier grid or an axis-aligned crop of it (origin must sit on a voxel).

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
            return Prediction(forecast, provenance)
        except Exception:
            (job / "forecast.npz").unlink(missing_ok=True)   # never serve partial output
            raise
        finally:
            self._lock.release()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
