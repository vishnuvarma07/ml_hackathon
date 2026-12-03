"""Runtime settings, all overridable with environment variables."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    checkpoint: Path | None
    model_python: str
    model_device: str
    model_timeout_s: float
    ml_repo_root: Path


def load_settings() -> Settings:
    checkpoint = os.environ.get("LUNGTWIN_CHECKPOINT")
    return Settings(
        data_dir=Path(os.environ.get("LUNGTWIN_DATA_DIR", REPO_ROOT / "demo_data")).resolve(),
        checkpoint=Path(checkpoint).resolve() if checkpoint else None,
        model_python=os.environ.get("LUNGTWIN_PYTHON", sys.executable),
        model_device=os.environ.get("LUNGTWIN_DEVICE", "cpu"),
        model_timeout_s=float(os.environ.get("LUNGTWIN_MODEL_TIMEOUT", "600")),
        ml_repo_root=Path(os.environ.get("LUNGTWIN_ML_ROOT", REPO_ROOT)).resolve(),
    )
