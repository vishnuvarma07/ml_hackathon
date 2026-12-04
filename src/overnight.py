"""Run a frozen large-cohort experiment with durable local logs."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .data import save


def run(manifest, reuse, config, directory, max_gib, qc=None, test_exclude=None):
    directory.mkdir(parents=True, exist_ok=True)
    qc = qc or manifest.with_name("cohort1000-processed.json")
    checkpoint = Path("models/cohort1000.pt")
    status = directory / "status.json"
    if status.exists() or checkpoint.exists():
        raise ValueError("Use a new run directory and checkpoint for a new overnight experiment")
    started = time.time()
    phase = "download_and_qc"

    def update(phase, **fields):
        save(status, dict(phase=phase, pid=os.getpid(), elapsed_seconds=time.time() - started, **fields))

    def command(module, *args):
        return [sys.executable, "-u", "-m", f"src.{module}", *map(str, args)]

    def logged(name, arguments):
        with (directory / f"{name}.log").open("ab") as log:
            return subprocess.run(arguments, stdout=log, stderr=subprocess.STDOUT).returncode

    qc_job = None
    windows = sys.platform == "win32"
    if windows:
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise OSError("Windows did not accept the keep-awake request")
    try:
        update(phase)
        with (directory / "qc.log").open("ab") as qc_log:
            qc_job = subprocess.Popen(command("preprocess", "--manifest", manifest, "--qc-manifest", qc,
                                      "--reuse-qc", reuse, "--workers", 3,
                                      "--await-raw-seconds", 36000),
                                      stdout=qc_log, stderr=subprocess.STDOUT)
        for _ in range(3):
            if logged("download", command("data", "download", "--approve", "--manifest", manifest,
                                          "--max-gib", max_gib, "--workers", 4)) == 0:
                break
        else:
            raise RuntimeError("Series downloads still failing after three passes")
        phase = "qc"
        update(phase)
        qc_exit = qc_job.wait()
        rows = json.loads(qc.read_text(encoding="utf-8"))
        planned = json.loads(manifest.read_text(encoding="utf-8"))
        accepted = [row for row in rows if row["preprocessing_status"] == "ready"]
        counts = {split: sum(r["split"] == split for r in accepted) for split in ("train", "val", "test")}
        if (qc_exit not in (0, 1) or len(rows) != len(planned)
                or any(r["preprocessing_status"] not in {"ready", "failed"} for r in rows)):
            raise RuntimeError("Preprocessing did not produce a complete QC manifest")
        update(phase, accepted=len(accepted), splits=counts)
        if len(accepted) < 1000:
            raise RuntimeError(f"{len(accepted)} pairs passed QC; more candidates are needed to reach 1,000")
        phase = "training"
        update(phase, accepted=len(accepted), splits=counts)
        if logged("train", command("train", "--config", config, "--manifest", qc, "--checkpoint", checkpoint)):
            raise RuntimeError("Training exited with an error")
        phase = "evaluation"
        update(phase, accepted=len(accepted), splits=counts)
        prior = json.loads(config.read_text(encoding="utf-8"))["warm_start"]
        for name, weights in (("new", checkpoint), ("prior", prior)):
            if logged(f"evaluate-{name}", command("evaluate", "--manifest", qc, "--exclude-manifest", test_exclude or reuse,
                        "--checkpoint", weights, "--output", directory / name, "--geometry")):
                raise RuntimeError(f"{name} checkpoint evaluation exited with an error")
        update("complete", accepted=len(accepted), splits=counts, checkpoint=str(checkpoint))
    except (OSError, ValueError, RuntimeError) as error:
        update("failed", step=phase, reason=str(error))
        raise
    finally:
        if qc_job is not None and qc_job.poll() is None:
            qc_job.terminate()
            qc_job.wait()
        if windows:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reuse-qc", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-gib", type=int, default=192)
    parser.add_argument("--qc-manifest", type=Path)
    parser.add_argument("--test-exclude", type=Path)
    args = parser.parse_args()
    run(args.manifest, args.reuse_qc, args.config, args.output, args.max_gib,
        args.qc_manifest, args.test_exclude)
