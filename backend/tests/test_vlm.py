from __future__ import annotations

import io

import pytest
from PIL import Image

from app.vlm import service as vlm_service
from app.vlm.schemas import VlmPredictRequest


def png_bytes(size: tuple[int, int] = (200, 120)) -> bytes:
    image = Image.new("RGB", size, "#4477aa")
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _setup_dataset(client, task_type: str = "detect"):
    dataset = client.post("/api/datasets", json={"name": "vlm-demo", "task_type": task_type}).json()
    dataset_id = dataset["id"]
    class_label = client.post(
        f"/api/datasets/{dataset_id}/classes",
        json={"name": "person", "color": "#ef4444"},
    ).json()
    image = client.post(
        f"/api/datasets/{dataset_id}/images/upload",
        files={"files": ("person.png", png_bytes(), "image/png")},
    ).json()["items"][0]
    return dataset_id, class_label, image


def test_vlm_settings_are_persisted_and_key_masked(client):
    initial = client.get("/api/vlm/settings")
    assert initial.status_code == 200
    assert initial.json()["enabled"] is False
    assert initial.json()["api_key_configured"] is False

    updated = client.put(
        "/api/vlm/settings",
        json={
            "enabled": True,
            "api_base": "https://api.ultralytics.com",
            "model": "vlm-4b",
            "api_key": "ul_secret",
            "timeout_seconds": 30,
        },
    )
    assert updated.status_code == 200, updated.text
    body = updated.json()
    assert body["enabled"] is True
    assert body["api_key_configured"] is True
    assert "api_key" not in body

    reloaded = client.get("/api/vlm/settings").json()
    assert reloaded["api_key_configured"] is True
    assert reloaded["model"] == "vlm-4b"


def test_vlm_predict_maps_classes_and_drops_unknown(client, monkeypatch):
    dataset_id, class_label, image = _setup_dataset(client)
    client.put(
        "/api/vlm/settings",
        json={"enabled": True, "api_base": "https://api.ultralytics.com", "model": "vlm-4b", "api_key": "ul_secret"},
    )

    captured = {}

    def fake_call(self, config, model, task, classes, path):
        captured.update(model=model, task=task, classes=classes)
        return [
            {"name": "person", "class": 0, "confidence": 0.9, "box": {"x1": 10, "y1": 12, "x2": 60, "y2": 70}},
            {"name": "ghost", "class": 1, "box": {"x1": 0, "y1": 0, "x2": 5, "y2": 5}},
        ]

    monkeypatch.setattr(vlm_service.VlmService, "_call_platform", fake_call)

    response = client.post(
        "/api/vlm/predict",
        json={"image_id": image["id"], "task": "detect", "classes": ["person", "ghost"]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert captured["classes"] == ["person"]
    assert captured["task"] == "detect"
    assert body["raw_count"] == 2
    assert body["unmatched_count"] == 1
    assert len(body["proposals"]) == 1
    proposal = body["proposals"][0]
    assert proposal["class_id"] == class_label["id"]
    assert proposal["type"] == "bbox"
    assert proposal["bbox"] == {"x": 10.0, "y": 12.0, "width": 50.0, "height": 58.0}


def test_vlm_predict_requires_enabled_and_key(client):
    dataset_id, class_label, image = _setup_dataset(client)
    disabled = client.post("/api/vlm/predict", json={"image_id": image["id"], "task": "detect"})
    assert disabled.status_code == 422
    assert "关闭" in disabled.json()["error"]["message"]


def test_vlm_predict_rejects_task_mismatch(client):
    dataset_id, class_label, image = _setup_dataset(client, task_type="detect")
    client.put(
        "/api/vlm/settings",
        json={"enabled": True, "api_base": "https://api.ultralytics.com", "model": "vlm-4b", "api_key": "ul_secret"},
    )
    mismatch = client.post("/api/vlm/predict", json={"image_id": image["id"], "task": "segment"})
    assert mismatch.status_code == 422
    assert "segment" in mismatch.json()["error"]["message"]
