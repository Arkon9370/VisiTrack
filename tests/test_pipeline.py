import io
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def wait_for_job(client, headers, job, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/jobs/{job['id']}", headers=headers)
        assert response.status_code == 200
        state = response.json()
        if state["status"] in {"succeeded", "cancelled", "failed", "interrupted"}:
            assert state["status"] == "succeeded", state
            return state
        time.sleep(0.25)
    pytest.fail(f"Timed out waiting for {job}")


def test_worker_train_calibrate_promote_and_rollback(temp_data_dir, monkeypatch, request):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.setenv("VISITRACK_MOCK_ML", "1")
    monkeypatch.setenv("LIVENESS_ENABLED", "0")
    client = request.getfixturevalue("client")
    headers = request.getfixturevalue("admin_headers")
    image = io.BytesIO()
    Image.fromarray(np.random.default_rng(4).integers(35, 220, (160, 160, 3), dtype=np.uint8)).save(image, "PNG")
    jpeg = ("face.png", image.getvalue(), "image/png")

    def enroll(name, store):
        response = client.post(
            "/api/v1/recognition/register", headers=headers,
            data={"display_name": name, "consent": "true", "store_crops": str(store).lower(),
                  "confirm_different_person": "true"},  # both people use the same generated picture
            files=[("images", jpeg)] * 3,
        )
        assert response.status_code == 201, response.text
        return response.json()["user_id"]

    kept, needs = enroll("Crops retained", True), enroll("Embeddings only", False)
    response = client.post("/api/v1/jobs/train", headers=headers, json={
        "name": "CPU smoke", "config": {"smoke": True, "epochs": 1, "head_epochs": 0, "loss": "ce"},
    })
    assert response.status_code == 202, response.text
    state = wait_for_job(client, headers, response.json())
    assert state["result"]["synthetic"] is True
    assert any(event.get("event") == "epoch" for event in state["events"])
    assert Path(state["result"]["checkpoint"]).is_file()
    model = f"run-{state['id'][:8]}"
    baseline = client.get("/api/v1/models", headers=headers).json()["active"]
    from shutil import copytree

    synthetic_id = "1" * 32
    copytree(Path(state["result"]["checkpoint"]).parent / "synthetic", temp_data_dir / "datasets" / synthetic_id)
    response = client.post(f"/api/v1/models/{model}/evaluate", headers=headers, json={
        "dataset": synthetic_id, "calibrate": True, "target": "far", "far": 0.01,
    })
    assert response.status_code == 202, response.text
    evaluation = wait_for_job(client, headers, response.json())
    assert evaluation["result"]["candidate"]["operating_far"] <= 0.01
    assert evaluation["result"]["baseline"]["n_genuine_pairs"] > 0
    assert client.post(f"/api/v1/models/{model}/promote", headers=headers).status_code == 409
    response = client.post(f"/api/v1/models/{model}/promote?override=true", headers=headers)
    assert response.status_code == 202, response.text
    promoted = wait_for_job(client, headers, response.json())
    assert promoted["result"]["needs_reenrollment"] == 1
    assert client.get("/api/v1/models", headers=headers).json()["active"] == model
    assert client.get(f"/api/v1/users/{needs}", headers=headers).json()["needs_reenrollment"]
    assert not client.get(f"/api/v1/users/{kept}", headers=headers).json()["needs_reenrollment"]
    response = client.post("/api/v1/models/rollback/current", headers=headers)
    assert response.status_code == 202, response.text
    wait_for_job(client, headers, response.json())
    assert client.get("/api/v1/models", headers=headers).json()["active"] == baseline


def test_smoke_can_resume_same_training_loop(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    from training.train import RunConfig, run

    config = RunConfig(smoke=True, output=tmp_path, epochs=2, head_epochs=0, loss="arcface")

    def interrupt(event):
        if event.get("epoch") == 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(config, interrupt)
    assert run(config.model_copy(update={"resume": True}))["synthetic"]
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 2


def test_zip_import_and_disjoint_preprocessing(temp_data_dir, monkeypatch, request):
    from zipfile import ZipFile

    monkeypatch.setenv("VISITRACK_MOCK_ML", "1")
    client = request.getfixturevalue("client")
    headers = request.getfixturevalue("admin_headers")
    from training.train import synthetic_items

    archive = io.BytesIO()
    with ZipFile(archive, "w") as dataset:
        for identity, name, raw, _origin in synthetic_items():
            dataset.writestr(f"fixture/{identity}/{name}", raw)
    response = client.post("/api/v1/datasets/import", headers=headers, data={
        "name": "Generated import fixture", "source": "zip", "notes": "Generated test pixels", "authorized": "true",
    }, files={"archive": ("fixture.zip", archive.getvalue(), "application/zip")})
    assert response.status_code == 202, response.text
    imported = wait_for_job(client, headers, response.json())["result"]
    assert imported["identities"] == 8
    assert imported["images"] == 40
    identifier = imported["id"]
    response = client.post(f"/api/v1/datasets/{identifier}/preprocess", headers=headers)
    assert response.status_code == 202, response.text
    processed = wait_for_job(client, headers, response.json())["result"]
    assert processed["aligned"] > 12
    splits = [set(part) for part in processed["split"].values()]
    assert all(len(part) >= 2 for part in splits)
    assert sum(map(len, splits)) == len(set.union(*splits))
    sample = client.get(f"/api/v1/datasets/{identifier}/samples/0", headers=headers)
    assert sample.status_code == 200
    assert sample.headers["Content-Type"] == "image/jpeg"
