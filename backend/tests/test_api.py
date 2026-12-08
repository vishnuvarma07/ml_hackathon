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
if mode == "full":
    np.savez(out, hu=d["hu"].clip(-1000, 400) + 1, spacing_xyz=d["spacing_xyz"],
             origin_xyz=d["origin_xyz"], direction_xyz=d["direction_xyz"])
    sys.exit(0)
hu = d["hu"][2:6, 3:7, 4:8].clip(-1000, 400) + 1
origin = d["origin_xyz"] + np.array([4, 3, 2]) * d["spacing_xyz"]
np.savez(out, hu=hu, spacing_xyz=d["spacing_xyz"], origin_xyz=origin, direction_xyz=d["direction_xyz"])
'''

FAKE_MESH = '''
import sys, numpy as np
mode = open(__file__.replace("mesh.py", "MESH_MODE")).read().strip()
np.load(sys.argv[1])["hu"]
if mode == "fail":
    sys.exit(2)
header = (b"ply\\nformat binary_little_endian 1.0\\nelement vertex 3\\nproperty float x\\n"
          b"property float y\\nproperty float z\\nelement face 1\\n"
          b"property list uchar int vertex_indices\\nend_header\\n")
open(sys.argv[2], "wb").write(header + np.zeros(9, "<f4").tobytes() + bytes([3]) + np.arange(3, dtype="<i4").tobytes())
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
    (ml / "src" / "mesh.py").write_text(FAKE_MESH)
    (ml / "src" / "MESH_MODE").write_text("ok")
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
    """Every number the results panel shows must appear verbatim in Kai's results file."""
    from app.config import REPO_ROOT
    body = build(tmp_path).get("/api/results").json()
    reported = body["reported"]
    text = (REPO_ROOT / reported["source"]).read_text(encoding="utf-8")
    for row in reported["rows"]:
        for key in ("count", "copy", "model", "other", "detail"):
            if row.get(key):
                assert row[key] in text, row[key]
    for note in reported["notes"]:
        assert note in text, note
    assert reported["verified_against_report"] is True
    assert body["imported"] is None


def _tiny_ply(path: Path):
    header = ("ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
              "property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n")
    faces = np.zeros(1, dtype=[("count", "u1"), ("indices", "<i4", (3,))])
    faces["count"], faces["indices"] = 3, [0, 1, 2]
    path.write_bytes(header.encode() + np.eye(3, dtype="<f4").tobytes() + faces.tobytes())


def test_demo_package_import_and_meshes(tmp_path):
    import subprocess
    package = tmp_path / "pkg"
    package.mkdir()
    rng = np.random.default_rng(1)
    geometry = dict(spacing_xyz=np.array([2.0, 2, 2]), origin_xyz=np.zeros(3), direction_xyz=np.eye(3))
    for name in ("earlier", "forecast", "actual"):
        np.savez(package / f"{name}.npz", hu=rng.uniform(-1000, 400, SHAPE).astype(np.float32), **geometry)
        _tiny_ply(package / f"{name}.ply")
    np.savez(package / "coverage.npz", covered=np.ones(SHAPE, bool), lung=np.ones(SHAPE, bool), **geometry)
    (package / "metrics.json").write_text(json.dumps(
        {"checkpoint_sha256": "abc", "copy_lung_mae_hu": 130.0, "forecast_lung_mae_hu": 110.0}))
    _tiny_ply(package / "earlier_airways.ply")
    (package / "layers.json").write_text(json.dumps({"coordinate_frame": "LPS_mm", "case": "typical", "layers": [
        {"role": "earlier", "layer": "airways", "file": "earlier_airways.ply", "segmentation": "test"}]}))
    data = tmp_path / "data"
    script = Path(__file__).resolve().parents[1] / "scripts" / "import_demo_package.py"
    env = {**__import__("os").environ, "LUNGTWIN_DATA_DIR": str(data)}
    subprocess.run([sys.executable, str(script), "--package", str(package), "--case-id", "typical",
                    "--label", "Typical"], check=True, env=env, capture_output=True)

    client = build(tmp_path)   # same data dir; adds synthetic case c1 next to the imported one
    detail = client.get("/api/cases/typical").json()
    assert detail["synthetic"] is False
    assert set(detail["meshes"]) == {"earlier", "predicted", "actual"}
    assert detail["layers"]["earlier"]["airways"]["provenance"]["segmentation"] == "test"
    assert set(detail["layers"]["predicted"]) == {"lung_surface"}
    assert detail["volumes"]["predicted"]["provenance"]["source"] == "precomputed"
    assert detail["measured_metrics"]["case"]["model_lung_mae_hu"] == 110.0
    response = client.get("/api/cases/typical/meshes/predicted")
    assert response.status_code == 200 and response.content.startswith(b"ply\n")
    assert json.loads(response.headers["x-mesh-meta"])["faces"] == 1
    assert client.get("/api/cases/typical/meshes/bogus").status_code == 404

    # A live run replaces the forecast volume, so the precomputed forecast surface must be hidden.
    assert client.post("/api/cases/typical/predict").status_code == 200
    assert client.get("/api/cases/typical/meshes/predicted").status_code == 422
    assert "predicted" in client.get("/api/cases/typical").json()["mesh_errors"]


def test_anatomy_layers(tmp_path):
    client = build(tmp_path)
    case = tmp_path / "data" / "cases" / "c1"
    for name in ("lung.ply", "airways.ply", "fc_airways.ply", "ref_vessels.ply"):
        _tiny_ply(case / name)
    (case / "nodules.json").write_text(json.dumps(
        {"coordinate_frame": "LPS_mm", "points": [{"xyz_mm": [1, 2, 3], "label": "N1"}]}))
    (case / "bad.json").write_text(json.dumps({"coordinate_frame": "RAS", "points": [{"xyz_mm": [1, 2, 3]}]}))
    manifest = json.loads((case / "case.json").read_text())
    manifest["meshes"] = {"earlier": {"file": "lung.ply"}}            # legacy format
    manifest["volumes"]["predicted"] = {"file": "e.npz"}               # a precomputed forecast
    manifest["layers"] = {
        "earlier": {"airways": {"file": "airways.ply", "segmentation": "synthetic"},
                    "nodule_markers": {"file": "nodules.json"},
                    "ribs_spine": {"file": "../../../etc/passwd"},  # escapes the case dir
                    "made_up": {"file": "airways.ply"}},             # not allowlisted: ignored
        "predicted": {"airways": {"file": "fc_airways.ply", "forecast_revision": "rev1"},
                      "pulmonary_vessels": {"file": "ref_vessels.ply", "derived_from": "earlier"}},
        "actual": {"nodule_markers": {"file": "bad.json"}},
    }
    (case / "case.json").write_text(json.dumps(manifest))

    detail = client.get("/api/cases/c1").json()
    assert detail["meshes"]["earlier"]["layer"] == "lung_surface"          # legacy still works
    assert set(detail["layers"]["earlier"]) == {"lung_surface", "airways", "nodule_markers"}
    assert "made_up" not in detail["layer_errors"].get("earlier", {})
    assert "not found" in detail["layer_errors"]["earlier"]["ribs_spine"]
    assert "LPS_mm" in detail["layer_errors"]["actual"]["nodule_markers"]
    assert detail["layers"]["predicted"]["pulmonary_vessels"]["baseline_reference"] is True
    assert detail["layers"]["predicted"]["airways"]["provenance"]["forecast_revision"] == "rev1"

    assert client.get("/api/cases/c1/meshes/earlier").content.startswith(b"ply\n")
    assert client.get("/api/cases/c1/meshes/earlier/airways").content.startswith(b"ply\n")
    points = client.get("/api/cases/c1/meshes/earlier/nodule_markers").json()
    assert points["points"] == [{"xyz_mm": [1.0, 2.0, 3.0], "label": "N1"}]
    missing = client.get("/api/cases/c1/meshes/actual/pulmonary_vessels")
    assert missing.status_code == 422
    assert missing.json()["error"]["message"] == "Pulmonary vessels unavailable for this follow-up"
    assert client.get("/api/cases/c1/meshes/earlier/made_up").status_code == 404
    assert client.get("/api/cases/c1/meshes/bogus/airways").status_code == 404

    # Live run: forecast-derived layer hidden, baseline reference kept.
    assert client.post("/api/cases/c1/predict").status_code == 200
    detail = client.get("/api/cases/c1").json()
    assert "airways" in detail["layer_errors"]["predicted"]
    assert "pulmonary_vessels" in detail["layers"]["predicted"]
    # The fake model returns a crop, so no live surface is made, and the reason is shown.
    assert detail["layer_errors"]["predicted"]["lung_surface"].startswith("Live surface unavailable: ")
    # The packaged forecast's layers are still available on request.
    packaged = client.get("/api/cases/c1?forecast=precomputed").json()
    assert packaged["forecast"]["source"] == "precomputed"
    assert "airways" in packaged["layers"]["predicted"]


def test_no_forecast_hides_forecast_layers(tmp_path):
    client = build(tmp_path)
    case = tmp_path / "data" / "cases" / "c1"
    _tiny_ply(case / "ref.ply")
    manifest = json.loads((case / "case.json").read_text())
    manifest["layers"] = {"predicted": {"airways": {"file": "ref.ply", "derived_from": "earlier"}}}
    (case / "case.json").write_text(json.dumps(manifest))
    detail = client.get("/api/cases/c1").json()
    assert detail["forecast"]["source"] is None
    assert "predicted" not in detail["layers"] and "predicted" not in detail["volumes"]


def test_live_runs_have_revisions_and_their_own_surface(tmp_path):
    client = build(tmp_path, fake_mode="full")
    ml, case = tmp_path / "ml" / "src", tmp_path / "data" / "cases" / "c1"

    first = client.post("/api/cases/c1/predict").json()
    assert first["surface"]["status"] == "ok" and first["volume"]["offset_zyx"] == [0, 0, 0]
    r1 = first["revision"]
    detail = client.get("/api/cases/c1").json()
    assert detail["forecast"]["source"] == "live" and detail["forecast"]["revision"] == r1
    surface = detail["layers"]["predicted"]["lung_surface"]
    assert surface["provenance"]["forecast_revision"] == r1
    assert surface["provenance"]["source"] == "live_model"
    mesh = client.get(f"/api/cases/c1/meshes/predicted/lung_surface?revision={r1}")
    assert mesh.status_code == 200 and mesh.content.startswith(b"ply\n")

    r2 = client.post("/api/cases/c1/predict").json()["revision"]
    assert r2 != r1
    stale = client.get(f"/api/cases/c1/volumes/predicted?revision={r1}")
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "stale_revision"
    assert client.get(f"/api/cases/c1/meshes/predicted/lung_surface?revision={r1}").status_code == 409
    assert client.get(f"/api/cases/c1/volumes/predicted?revision={r2}").status_code == 200

    # Surface failure: the forecast is still published, the surface says why it is missing.
    (ml / "MESH_MODE").write_text("fail")
    r3 = client.post("/api/cases/c1/predict").json()
    assert r3["surface"]["status"] == "unavailable" and "exit 2" in r3["surface"]["reason"]
    failed = client.get("/api/cases/c1/meshes/predicted/lung_surface")
    assert failed.status_code == 422
    assert failed.json()["error"]["message"].startswith("Live surface unavailable: surface extraction failed")

    # Inference failure: nothing is published; the previous run stays the current one.
    (ml / "MODE").write_text("fail")
    assert client.post("/api/cases/c1/predict").status_code == 500
    assert client.get("/api/cases/c1").json()["forecast"]["revision"] == r3["revision"]
    assert not list((case / "predictions" / "runs").glob(".partial-*"))

    # Old runs are pruned; the pointer file is the only "latest" record.
    (ml / "MODE").write_text("full")
    for _ in range(6):
        assert client.post("/api/cases/c1/predict").status_code == 200
    assert len(list((case / "predictions" / "runs").iterdir())) == 5
    assert not (case / "predictions" / "latest.npz").exists()

    # No precomputed forecast in this case: asking for it is an explicit error, not a fallback.
    assert client.get("/api/cases/c1/volumes/predicted?forecast=precomputed").status_code == 422
    assert client.get("/api/cases/c1?forecast=bogus").status_code == 404


def test_legacy_live_prediction_still_reads(tmp_path):
    client = build(tmp_path)
    folder = tmp_path / "data" / "cases" / "c1" / "predictions"
    write_npz(folder / "latest.npz", make_volume(np.zeros(SHAPE), **GEOM))
    (folder / "latest.json").write_text(json.dumps({"source": "live_model"}))
    detail = client.get("/api/cases/c1").json()
    assert detail["forecast"]["revision"] == "legacy"
    assert detail["layer_errors"]["predicted"]["lung_surface"].startswith("Live surface unavailable")


def test_layer_import_rejects_missing_metadata(tmp_path):
    import subprocess
    package = tmp_path / "pkg"
    package.mkdir()
    geometry = dict(spacing_xyz=np.array([2.0, 2, 2]), origin_xyz=np.zeros(3), direction_xyz=np.eye(3))
    for name in ("earlier", "forecast", "actual"):
        np.savez(package / f"{name}.npz", hu=np.zeros(SHAPE, np.float32), **geometry)
    np.savez(package / "coverage.npz", covered=np.ones(SHAPE, bool), lung=np.ones(SHAPE, bool), **geometry)
    (package / "metrics.json").write_text(json.dumps({"copy_lung_mae_hu": 1.0, "forecast_lung_mae_hu": 1.0}))
    _tiny_ply(package / "fc.ply")
    (package / "layers.json").write_text(json.dumps({"coordinate_frame": "LPS_mm", "layers": [
        {"role": "predicted", "layer": "airways", "file": "fc.ply", "segmentation": "test"}]}))
    script = Path(__file__).resolve().parents[1] / "scripts" / "import_demo_package.py"
    env = {**__import__("os").environ, "LUNGTWIN_DATA_DIR": str(tmp_path / "data")}
    result = subprocess.run([sys.executable, str(script), "--package", str(package), "--case-id", "x",
                             "--label", "X"], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and "forecast_revision" in result.stderr


def test_finding_markers_link_roles_and_never_reach_the_model(tmp_path):
    client = build(tmp_path, fake_mode="full")
    case = tmp_path / "data" / "cases" / "c1"
    marker = lambda points: json.dumps({"coordinate_frame": "LPS_mm", "points": points})
    (case / "base.json").write_text(marker([{"xyz_mm": [0, 0, 0], "label": "N1", "finding_id": "F1"},
                                            {"xyz_mm": [2, 2, 2], "label": "old style"}]))
    (case / "obs.json").write_text(marker([{"xyz_mm": [1, 1, 1], "label": "N1", "finding_id": "F1"}]))
    (case / "bad_id.json").write_text(marker([{"xyz_mm": [0, 0, 0], "finding_id": "../x"}]))
    (case / "dup_id.json").write_text(marker([{"xyz_mm": [0, 0, 0], "finding_id": "F1"},
                                              {"xyz_mm": [1, 0, 0], "finding_id": "F1"}]))
    manifest = json.loads((case / "case.json").read_text())
    manifest["layers"] = {"earlier": {"nodule_markers": {"file": "base.json"}},
                          "actual": {"nodule_markers": {"file": "obs.json"}}}
    (case / "case.json").write_text(json.dumps(manifest))

    base = client.get("/api/cases/c1/meshes/earlier/nodule_markers").json()["points"]
    assert base[0]["finding_id"] == "F1" and "finding_id" not in base[1]   # old files stay readable
    assert client.get("/api/cases/c1/meshes/actual/nodule_markers").json()["points"][0]["finding_id"] == "F1"
    detail = client.get("/api/cases/c1").json()
    assert detail["reference"]["direction_xyz"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    for bad, reason in (("bad_id.json", "invalid finding_id"), ("dup_id.json", "twice")):
        manifest["layers"]["actual"]["nodule_markers"]["file"] = bad
        (case / "case.json").write_text(json.dumps(manifest))
        response = client.get("/api/cases/c1/meshes/actual/nodule_markers")
        assert response.status_code == 422 and reason in response.json()["error"]["message"]

    # The forecast request carries only the earlier CT and its geometry: no follow-up marker.
    assert client.post("/api/cases/c1/predict").status_code == 200
    job = next((tmp_path / "data" / "jobs").iterdir())
    with np.load(job / "input.npz") as sent:
        assert set(sent.files) == {"hu", "spacing_xyz", "origin_xyz", "direction_xyz"}
        with np.load(case / "e.npz") as earlier:
            assert np.allclose(sent["hu"], earlier["hu"])


def test_contour_mesh_is_distinct_from_marker_and_forecast_reference(tmp_path):
    client = build(tmp_path)
    case = tmp_path / "data" / "cases" / "c1"
    _tiny_ply(case / "contour.ply")
    manifest_path = case / "case.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["volumes"]["predicted"] = {"file": "e.npz"}
    manifest["layers"] = {
        "earlier": {"nodule_surface": {"file": "contour.ply", "segmentation": "Synthetic contour"}},
        "predicted": {"nodule_surface": {"file": "contour.ply", "derived_from": "earlier"}},
    }
    manifest_path.write_text(json.dumps(manifest))
    detail = client.get("/api/cases/c1").json()
    assert detail["layers"]["earlier"]["nodule_surface"]["geometry"] == "mesh"
    assert detail["layer_errors"]["predicted"]["nodule_surface"] == "No usable forecast contour"
    assert client.get("/api/cases/c1/meshes/earlier/nodule_surface").content.startswith(b"ply\n")
    assert client.get("/api/cases/c1/meshes/predicted/nodule_surface").status_code == 422
