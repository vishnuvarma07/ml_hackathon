"""API tests on synthetic data only. Run from backend/: .venv/bin/python -m pytest -q"""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.volumes import make_volume, write_npz

GEOM = dict(spacing_xyz=(2, 2, 2), origin_xyz=(-10.0, -20.0, -30.0), direction_xyz=np.eye(3))
SHAPE = (8, 10, 12)

FAKE_MODEL = '''
import sys, numpy as np
src, out = sys.argv[1], sys.argv[2]
d = dict(np.load(src))
mode = open(__file__.replace("model.py", "MODE")).read().strip()
if mode == "fail":
    sys.exit(3)
hu = d["hu"][2:6, 3:7, 4:8].clip(-1000, 400) + 1
origin = d["origin_xyz"] + np.array([4, 3, 2]) * d["spacing_xyz"]
np.savez(out, hu=hu, spacing_xyz=d["spacing_xyz"], origin_xyz=origin, direction_xyz=d["direction_xyz"])
'''


def build(tmp: Path, checkpoint=True, fake_mode="crop"):
    case = tmp / "data" / "cases" / "c1"
    rng = np.random.default_rng(0)
    write_npz(case / "e.npz", make_volume(rng.uniform(-1000, 500, SHAPE), **GEOM))
    write_npz(case / "a.npz", make_volume(rng.uniform(-1000, 500, SHAPE), **GEOM))
    (case / "case.json").write_text(json.dumps({
        "contract_version": 1, "label": "Synthetic unit case", "synthetic": True,
        "volumes": {"earlier": {"file": "e.npz"}, "actual": {"file": "a.npz"}},
        "measured_metrics": None}))
    ml = tmp / "ml"
    (ml / "src").mkdir(parents=True)
    (ml / "src" / "__init__.py").write_text("")
    (ml / "src" / "model.py").write_text(FAKE_MODEL)
    (ml / "src" / "MODE").write_text(fake_mode)
    ckpt = tmp / "fake.pt"
    if checkpoint:
        ckpt.write_bytes(b"not a real checkpoint")
    settings = Settings(tmp / "data", ckpt if checkpoint else None, sys.executable, "cpu", 60, ml)
    app = create_app(settings)
    app.state.adapter._torch_ok = True   # the fake model does not need torch
    return TestClient(app)


def test_cases_and_volume_bytes(tmp_path):
    client = build(tmp_path)
    assert client.get("/api/cases").json()["cases"][0]["synthetic"] is True
    detail = client.get("/api/cases/c1").json()
    assert set(detail["volumes"]) == {"earlier", "actual", "baseline"}
    response = client.get("/api/cases/c1/volumes/earlier")
    meta = json.loads(response.headers["x-volume-meta"])
    assert meta["shape_zyx"] == list(SHAPE) and meta["offset_zyx"] == [0, 0, 0]
    assert len(response.content) == np.prod(SHAPE) * 2
    baseline = np.frombuffer(client.get("/api/cases/c1/volumes/baseline").content, "<i2")
    assert baseline.max() <= 400 and baseline.min() >= -1000


def test_no_checkpoint_says_model_unavailable(tmp_path):
    client = build(tmp_path, checkpoint=False)
    response = client.post("/api/cases/c1/predict")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert response.json()["error"]["message"].startswith("Model unavailable")
    assert client.get("/api/cases/c1/volumes/predicted").status_code == 422


def test_live_prediction_crop_is_placed_on_reference_grid(tmp_path):
    client = build(tmp_path)
    response = client.post("/api/cases/c1/predict")
    assert response.status_code == 200, response.text
    volume = response.json()["volume"]
    assert volume["shape_zyx"] == [4, 4, 4] and volume["offset_zyx"] == [2, 3, 4]
    assert volume["provenance"]["source"] == "live_model"
    assert volume["provenance"]["input_synthetic"] is True


def test_model_failure_is_reported_without_partial_output(tmp_path):
    client = build(tmp_path, fake_mode="fail")
    response = client.post("/api/cases/c1/predict")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "prediction_failed"
    assert client.get("/api/cases/c1/volumes/predicted").status_code == 422


def test_unknown_case_and_kind(tmp_path):
    client = build(tmp_path)
    assert client.get("/api/cases/nope").status_code == 404
    assert client.get("/api/cases/../etc").status_code == 404
    assert client.get("/api/cases/c1/volumes/bogus").status_code == 404


def test_misaligned_crop_is_rejected(tmp_path):
    from app.volumes import VolumeError, offset_on
    reference = make_volume(np.zeros(SHAPE), **GEOM)
    shifted = make_volume(np.zeros((2, 2, 2)), (2, 2, 2), (-9.0, -20.0, -30.0), np.eye(3))
    with pytest.raises(VolumeError, match="not on a voxel"):
        offset_on(reference, shifted, "predicted")


def test_reported_results_match_kais_report(tmp_path):
    """Every number the results panel shows must appear verbatim in reports/pilot-results.md."""
    from app.config import REPO_ROOT
    body = build(tmp_path).get("/api/results").json()
    reported = body["reported"]
    text = (REPO_ROOT / reported["source"]).read_text(encoding="utf-8")
    for row in reported["rows"]:
        for value in row["values"]:
            assert value in text, value
    assert reported["verified_against_report"] is True
    assert body["imported"] is None
