from io import BytesIO

import numpy as np

from test_api import GEOM, SHAPE, build


def payload(**changes):
    stream = BytesIO()
    np.savez_compressed(stream, **{"hu": np.full(SHAPE, -650, np.float32), **GEOM, **changes})
    return stream.getvalue()


def upload(client, data, **headers):
    return client.post("/api/cases/import", content=data,
                       headers={"content-type": "application/octet-stream", "x-case-label": "Import test", **headers})


def test_import_and_inference_retry(tmp_path):
    client = build(tmp_path, fake_mode="full")
    added = upload(client, payload())
    assert added.status_code == 201, added.text
    info = added.json()
    assert info["baseline_surface"]["status"] == "ok"
    assert info["imported"] and info["case_id"].startswith("import-")
    assert info["reference"]["shape_zyx"] == list(SHAPE)
    path = "/api/cases/" + info["case_id"]
    assert set(client.get(path).json()["volumes"]) == {"earlier", "baseline"}
    assert client.get(path + "/volumes/actual").status_code == 422
    baseline_mesh = client.get(path + "/meshes/earlier/lung_surface")
    assert baseline_mesh.status_code == 200 and baseline_mesh.content.startswith(b"ply")
    first = client.post(path + "/predict")
    assert first.status_code == 200, first.text
    rev = first.json()["revision"]
    assert client.get(path + "/meshes/predicted/lung_surface?revision=" + rev).status_code == 200
    assert client.get(path + "/meshes/predicted/airways?revision=" + rev).status_code == 422
    (tmp_path / "ml/src/MODE").write_text("fail")
    assert client.post(path + "/predict").status_code == 500
    assert client.get(path).json()["forecast"]["revision"] == rev
    assert client.get(path + "/volumes/earlier").status_code == 200


def test_bad_imports_leave_no_case_or_upload(tmp_path):
    client = build(tmp_path, checkpoint=False)
    too_long = {"content-length": str(128 * 1024 * 1024 + 1)}
    assert upload(client, b"text", **{"content-type": "text/plain"}).status_code == 415
    assert upload(client, b"not ZIP").status_code == 422
    assert upload(client, payload(spacing_xyz=(1, 1, 2))).status_code == 422
    assert upload(client, payload(hu=np.array([[[float("nan")]]], dtype=np.float32))).status_code == 422
    assert upload(client, payload(), **too_long).status_code == 413
    assert upload(client, payload(hu=np.zeros((513, 1, 1), dtype=np.float32))).status_code == 422
    assert len(client.get("/api/cases").json()["cases"]) == 1
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["cases"]
    valid = upload(client, payload()).json()
    path = "/api/cases/" + valid["case_id"]
    assert client.post(path + "/predict").status_code == 503
    assert client.get(path + "/volumes/earlier").status_code == 200

def test_import_survives_baseline_mesh_failure(tmp_path):
    client = build(tmp_path)
    (tmp_path / "ml/src/MESH_MODE").write_text("fail")
    added = upload(client, payload())
    assert added.status_code == 201
    path = "/api/cases/" + added.json()["case_id"]
    assert client.get(path + "/volumes/earlier").status_code == 200
    assert "surface extraction failed" in client.get(path).json()["layer_errors"]["earlier"]["lung_surface"]

def test_imported_branches_are_scoped_to_their_ct_revision(tmp_path):
    import json
    from test_api import _tiny_ply

    client = build(tmp_path, fake_mode="full")
    info = upload(client, payload()).json()
    folder = tmp_path / "data/cases" / info["case_id"]
    url = "/api/cases/" + info["case_id"]

    def add_layer(parent):
        staged = parent / "internal-anatomy"
        staged.mkdir()
        _tiny_ply(staged / "airways.ply")
        (staged / "layers.json").write_text(json.dumps({"layers": {
            "airways": {"file": "airways.ply", "segmentation": "test segmentation"}
        }}))

    add_layer(folder)
    assert client.get(url + "/meshes/earlier/airways").status_code == 200
    assert client.post(url + "/anatomy/earlier").status_code == 200
    one = client.post(url + "/predict").json()["revision"]
    add_layer(folder / "predictions/runs" / one)
    first = client.get(url).json()
    assert first["layers"]["predicted"]["airways"]["provenance"]["forecast_revision"] == one
    assert client.post(url + "/anatomy/predicted?revision=" + one).status_code == 200
    two = client.post(url + "/predict").json()["revision"]
    assert two != one
    assert client.get(url + "/meshes/predicted/airways?revision=" + one).status_code == 409
    assert client.get(url + "/meshes/predicted/airways?revision=" + two).status_code == 422
    assert client.post(url + "/anatomy/predicted?revision=" + one).status_code == 409

def test_imported_contour_builds_a_surface_only_for_exact_source(tmp_path):
    from hashlib import sha256

    client = build(tmp_path)
    info = upload(client, payload()).json()
    folder = tmp_path / "data/cases" / info["case_id"]
    url = "/api/cases/" + info["case_id"]
    mask = np.zeros(SHAPE, dtype=bool)
    mask[2:5, 2:5, 2:5] = True
    digest = sha256((folder / "earlier.npz").read_bytes()).hexdigest()

    def attach(source):
        stream = BytesIO()
        np.savez_compressed(stream, mask=mask, ct_sha256=source, **GEOM)
        return client.post(url + "/nodule-contour/earlier", content=stream.getvalue(),
                           headers={"Content-Type": "application/octet-stream"})

    assert attach("wrong CT").status_code == 422
    assert client.get(url + "/meshes/earlier/nodule_surface").status_code == 422
    valid = attach(digest)
    assert valid.status_code == 200, valid.text
    mesh = client.get(url + "/meshes/earlier/nodule_surface")
    assert mesh.status_code == 200 and mesh.content.startswith(b"ply")
    assert "User-supplied contour" in client.get(url).json()["layers"]["earlier"]["nodule_surface"]["provenance"]["segmentation"]
